"""持久状态：搬移标记范围 + 每块状态 + 每块最新写属主。

存储策略：快照（固定布局 + CRC32）+ 追加日志（每条记录带 CRC，写后 fsync）。
日志按记录数压缩（重写快照、截断日志）。崩溃后：

1. 载入最近一份完整快照（CRC 校验失败直接报错）；
2. 顺序回放日志，逐条 CRC 校验，遇到损坏尾巴即截断并停止；
3. 状态为 MIGRATING 的块由引擎回滚为 ON_SOURCE（崩溃时该块归属未定，
   恢复后重新搬移，保证不丢写）。

块状态机：ON_SOURCE -> MIGRATING -> ON_TARGET；
MIGRATING 是瞬态，仅在持有该块锁且日志已落盘时存在。
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from dataclasses import dataclass

# 块状态
ON_SOURCE = 0
MIGRATING = 1
ON_TARGET = 2

STATE_NAME = {ON_SOURCE: "ON_SOURCE", MIGRATING: "MIGRATING", ON_TARGET: "ON_TARGET"}

# 日志记录类型
J_MARK_RANGE = 1
J_BLOCK_STATE = 2
J_SET_OWNER = 3

_SNAP_MAGIC = b"BMST0001"
_JREC_MAGIC = b"BMJ1"
_JREC_HEADER = struct.Struct(">4sBHI")  # magic, type, payload_len, crc32
_SNAP_HEADER = struct.Struct(">8sIIIQqQ")  # magic,nblocks,src_bs,dst_bs,size,mark_begin,mark_end
_OWNER_NONE = 0xFFFF


class StateCorruptionError(RuntimeError):
    pass


@dataclass
class Geometry:
    size: int
    src_block_size: int
    dst_block_size: int

    @property
    def nblocks(self) -> int:
        return self.size // self.dst_block_size


class StateStore:
    def __init__(self, state_dir: str, geometry: Geometry) -> None:
        self.geometry = geometry
        self.dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.snap_path = os.path.join(state_dir, "state.snap")
        self.journal_path = os.path.join(state_dir, "state.journal")
        self._lock = threading.RLock()
        n = geometry.nblocks
        self.states = bytearray([ON_SOURCE]) * n
        self.owners = [_OWNER_NONE] * n
        self.mark_begin = -1
        self.mark_end = 0
        self.journal_records = 0
        self.journal_bytes = 0
        self.snapshots_written = 0
        self._load()
        # 回放后以追加方式打开日志
        self._jfd = os.open(self.journal_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)

    # ------------------------------------------------------------------ #
    # 载入与回放
    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if os.path.exists(self.snap_path):
            self._read_snapshot()
        if os.path.exists(self.journal_path):
            self._replay_journal()

    def _read_snapshot(self) -> None:
        with open(self.snap_path, "rb") as f:
            blob = f.read()
        hdr_size = _SNAP_HEADER.size
        if len(blob) < hdr_size:
            raise StateCorruptionError("快照过短")
        (
            magic,
            nblocks,
            src_bs,
            dst_bs,
            size,
            mark_begin,
            mark_end,
        ) = _SNAP_HEADER.unpack_from(blob, 0)
        if magic != _SNAP_MAGIC:
            raise StateCorruptionError("快照魔数错误")
        arrays_len = nblocks + nblocks * 2 + 4
        if len(blob) != hdr_size + arrays_len:
            raise StateCorruptionError("快照长度不符")
        body = blob[:-4]
        if zlib.crc32(body) & 0xFFFFFFFF != struct.unpack_from(">I", blob, len(blob) - 4)[0]:
            raise StateCorruptionError("快照 CRC 校验失败")
        g = self.geometry
        if (nblocks, src_bs, dst_bs, size) != (g.nblocks, g.src_block_size, g.dst_block_size, g.size):
            raise StateCorruptionError("快照几何参数与当前设备不符")
        off = hdr_size
        self.states = bytearray(blob[off : off + nblocks])
        off += nblocks
        self.owners = list(struct.unpack_from(f">{nblocks}H", blob, off))
        self.mark_begin, self.mark_end = mark_begin, mark_end

    def _replay_journal(self) -> None:
        with open(self.journal_path, "rb") as f:
            blob = f.read()
        pos = 0
        good_end = 0
        while pos < len(blob):
            if len(blob) - pos < _JREC_HEADER.size:
                break
            magic, rtype, plen, crc = _JREC_HEADER.unpack_from(blob, pos)
            if magic != _JREC_MAGIC or len(blob) - pos < _JREC_HEADER.size + plen:
                break
            payload = blob[pos + _JREC_HEADER.size : pos + _JREC_HEADER.size + plen]
            if zlib.crc32(blob[pos : pos + _JREC_HEADER.size - 4] + payload) & 0xFFFFFFFF != crc:
                break
            self._apply(rtype, payload)
            pos += _JREC_HEADER.size + plen
            good_end = pos
            self.journal_records += 1
        self.journal_bytes = good_end
        if good_end != len(blob):
            # 损坏的半条记录：截断，后续 append 从干净位置继续
            with open(self.journal_path, "r+b") as f:
                f.truncate(good_end)

    def _apply(self, rtype: int, payload: bytes) -> None:
        if rtype == J_MARK_RANGE:
            self.mark_begin, self.mark_end = struct.unpack(">qQ", payload)
        elif rtype == J_BLOCK_STATE:
            idx, state, owner = struct.unpack(">IBH", payload)
            self.states[idx] = state
            self.owners[idx] = owner
        elif rtype == J_SET_OWNER:
            idx, owner = struct.unpack(">IH", payload)
            self.owners[idx] = owner
        else:
            raise StateCorruptionError(f"未知日志记录类型 {rtype}")

    # ------------------------------------------------------------------ #
    # 追加日志
    # ------------------------------------------------------------------ #
    def _append(self, rtype: int, payload: bytes) -> None:
        hdr_no_crc = _JREC_MAGIC + struct.pack(">BH", rtype, len(payload))
        crc = zlib.crc32(hdr_no_crc + payload) & 0xFFFFFFFF
        rec = _JREC_HEADER.pack(_JREC_MAGIC, rtype, len(payload), crc) + payload
        os.write(self._jfd, rec)
        os.fsync(self._jfd)
        self.journal_records += 1
        self.journal_bytes += len(rec)

    # ------------------------------------------------------------------ #
    # 公共状态变更（全部先落日志再改内存）
    # ------------------------------------------------------------------ #
    def mark_range(self, begin: int, end: int) -> None:
        with self._lock:
            if not (0 <= begin <= end <= self.geometry.nblocks):
                raise ValueError("搬移范围越界")
            self._append(J_MARK_RANGE, struct.pack(">qQ", begin, end))
            self.mark_begin, self.mark_end = begin, end
            self._maybe_compact()

    def set_block_state(self, index: int, state: int, owner: int) -> None:
        with self._lock:
            self._append(J_BLOCK_STATE, struct.pack(">IBH", index, state, owner))
            self.states[index] = state
            self.owners[index] = owner
            self._maybe_compact()

    def set_owner(self, index: int, owner: int) -> None:
        with self._lock:
            self._append(J_SET_OWNER, struct.pack(">IH", index, owner))
            self.owners[index] = owner
            self._maybe_compact()

    # ------------------------------------------------------------------ #
    # 快照压缩
    # ------------------------------------------------------------------ #
    def _maybe_compact(self) -> None:
        threshold = max(16, self.geometry.nblocks // 2)
        if self.journal_records < threshold:
            return
        self.compact()

    def compact(self) -> None:
        with self._lock:
            n = self.geometry.nblocks
            g = self.geometry
            hdr = _SNAP_HEADER.pack(
                _SNAP_MAGIC, n, g.src_block_size, g.dst_block_size,
                g.size, self.mark_begin, self.mark_end,
            )
            arrays = bytes(self.states) + struct.pack(f">{n}H", *self.owners)
            crc = zlib.crc32(hdr + arrays) & 0xFFFFFFFF
            blob = hdr + arrays + struct.pack(">I", crc)
            tmp = self.snap_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.snap_path)
            self._fsync_dir()
            os.ftruncate(self._jfd, 0)
            self.journal_records = 0
            self.journal_bytes = 0
            self.snapshots_written += 1

    def _fsync_dir(self) -> None:
        dfd = os.open(self.dir, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def progress(self) -> tuple[int, int]:
        """返回 (已在目标盘的块数, 总块数)。"""
        with self._lock:
            return sum(1 for s in self.states if s == ON_TARGET), len(self.states)

    def inflight_blocks(self) -> list[int]:
        with self._lock:
            return [i for i, s in enumerate(self.states) if s == MIGRATING]

    def owner_summary(self) -> dict:
        with self._lock:
            summary: dict = {}
            for o in self.owners:
                name = "NONE" if o == _OWNER_NONE else str(o)
                summary[name] = summary.get(name, 0) + 1
            return summary

    def close(self) -> None:
        with self._lock:
            self.compact()
            os.fsync(self._jfd)
            os.close(self._jfd)
