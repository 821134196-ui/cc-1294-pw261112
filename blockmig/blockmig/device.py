"""模拟块设备。

设备只接受按自身物理块对齐的块 IO；半块/跨块写由 ``write_bytes`` 内部做
读-改-写，并把读改写产生的额外物理读单独计数。

统计口径（物理 IO，非逻辑 IO）：
    reads            物理块读次数（含读改写产生的读、后台搬移读）
    rmw_reads        其中由半块/跨块写的读改写产生的读
    writes           物理块写次数
    failed           被故障注入拒绝的 IO 次数

写始终以 O_DSYNC 打开，write 返回即视为落盘，用于崩溃恢复演示。
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass


class DeviceIOError(IOError):
    """设备故障（注入或真实 IO 错误）。"""


@dataclass
class DeviceStats:
    reads: int = 0
    rmw_reads: int = 0
    writes: int = 0
    failed: int = 0
    rmw_writes: int = 0  # 读改写最终落地的写（含整块写覆盖后的合并写，便于分析）

    def as_dict(self) -> dict:
        return {
            "reads": self.reads,
            "rmw_reads": self.rmw_reads,
            "writes": self.writes,
            "rmw_writes": self.rmw_writes,
            "failed": self.failed,
        }


class BlockDevice:
    """固定大小、固定物理块大小的块设备。

    参数
    ----
    path:   镜像文件路径
    size:   设备字节数（必须是 block_size 的整数倍）
    block_size: 物理块大小（源盘/目标盘可不同）
    create: True=新建并截断；False=打开已有镜像（恢复场景，不截断）
    read_latency_s: 每次物理块读的模拟延迟，用于把"读放大量"换算成时间
    """

    def __init__(
        self,
        path: str,
        size: int,
        block_size: int,
        *,
        create: bool = True,
        read_latency_s: float = 0.0,
    ) -> None:
        if size % block_size != 0:
            raise ValueError("size 必须是 block_size 的整数倍")
        self.path = path
        self.size = size
        self.block_size = block_size
        self.read_latency_s = read_latency_s
        self.stats = DeviceStats()
        self._lock = threading.Lock()
        # 故障注入：置位后所有读写直接失败，用于模拟源端中断
        self.faulted = False
        flags = os.O_RDWR | os.O_DSYNC
        try:
            self._fd = os.open(path, flags | (os.O_CREAT | os.O_TRUNC if create else os.O_CREAT))
        except OSError:
            # 个别文件系统不支持 O_DSYNC，退回普通打开
            self._fd = os.open(path, os.O_RDWR | os.O_CREAT | (os.O_TRUNC if create else 0))
        if create:
            os.ftruncate(self._fd, size)
        else:
            actual = os.fstat(self._fd).st_size
            if actual != size:
                raise ValueError(
                    f"设备镜像 {path} 大小 {actual} 与几何参数 {size} 不一致"
                )

    # ------------------------------------------------------------------ #
    # 故障注入
    # ------------------------------------------------------------------ #
    def inject_fault(self) -> None:
        """模拟设备掉线：此后所有 IO 抛 DeviceIOError。"""
        with self._lock:
            self.faulted = True

    def clear_fault(self) -> None:
        with self._lock:
            self.faulted = False

    def _check(self) -> None:
        if self.faulted:
            self.stats.failed += 1
            raise DeviceIOError(f"设备 {self.path} 处于故障状态")

    # ------------------------------------------------------------------ #
    # 原始块 IO（必须物理块对齐）
    # ------------------------------------------------------------------ #
    def read_block(self, block_index: int) -> bytes:
        with self._lock:
            self._check()
            if self.read_latency_s:
                time.sleep(self.read_latency_s)
            off = block_index * self.block_size
            data = os.pread(self._fd, self.block_size, off)
            if len(data) != self.block_size:
                raise IOError("短读")
            self.stats.reads += 1
            return data

    def write_block(self, block_index: int, data: bytes) -> None:
        if len(data) != self.block_size:
            raise ValueError("write_block 需要整块数据")
        with self._lock:
            self._check()
            off = block_index * self.block_size
            n = os.pwrite(self._fd, data, off)
            if n != self.block_size:
                raise IOError("短写")
            self.stats.writes += 1

    # ------------------------------------------------------------------ #
    # 字节区间 IO：内部按物理块拆分，半块写走读-改-写
    # ------------------------------------------------------------------ #
    def read_bytes(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError("读区间越界")
        if length == 0:
            return b""
        first = offset // self.block_size
        last = (offset + length - 1) // self.block_size
        out = bytearray()
        for bi in range(first, last + 1):
            out += self.read_block(bi)
        start = offset - first * self.block_size
        return bytes(out[start : start + length])

    def write_bytes(self, offset: int, data: bytes, *, count_rmw: bool = True) -> None:
        """写任意对齐的字节区间。

        覆盖到的每个物理块：整块命中则直接写；部分命中则先读旧块，
        在内存合并后整写（读-改-写）。
        """
        length = len(data)
        if offset < 0 or offset + length > self.size:
            raise ValueError("写区间越界")
        if length == 0:
            return
        first = offset // self.block_size
        last = (offset + length - 1) // self.block_size
        pos = 0
        for bi in range(first, last + 1):
            blk_off = bi * self.block_size
            seg_start = max(offset, blk_off)
            seg_end = min(offset + length, blk_off + self.block_size)
            seg = data[pos : pos + (seg_end - seg_start)]
            pos += seg_end - seg_start
            if seg_end - seg_start == self.block_size:
                self.write_block(bi, seg)
            else:
                # 读-改-写：读回剩余字节，合并，整写
                old = self.read_block(bi)
                if count_rmw:
                    self.stats.rmw_reads += 1
                merged = bytearray(old)
                lo = seg_start - blk_off
                merged[lo : lo + len(seg)] = seg
                self.write_block(bi, bytes(merged))
                if count_rmw:
                    self.stats.rmw_writes += 1

    def flush(self) -> None:
        with self._lock:
            os.fsync(self._fd)

    def close(self) -> None:
        with self._lock:
            try:
                os.fsync(self._fd)
            finally:
                os.close(self._fd)

    def reset_stats(self) -> None:
        self.stats = DeviceStats()
