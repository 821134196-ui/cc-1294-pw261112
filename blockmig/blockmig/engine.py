"""搬移引擎。

路由规则（按目标块切分逻辑地址）：

    块状态 ON_SOURCE  -> 读写都走源盘（写按源盘粒度，必要时源端读改写）
    块状态 ON_TARGET  -> 读写都走目标盘（半块/跨块写在目标端读改写）
    块状态 MIGRATING  -> 瞬态；其他线程在该块锁上等待，拿到锁后状态已定

并发协议：每个目标块一把锁。搬移线程与业务写线程对同一块互斥，
所以"搬移读源块 -> 写目标块 -> 翻状态"之间不可能插入业务写，
业务写要么落在源盘（随后被同一把锁内的搬移读带走），
要么落在目标盘（状态已翻转），不存在丢写窗口。
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from .device import BlockDevice, DeviceIOError
from .state import (
    MIGRATING,
    ON_SOURCE,
    ON_TARGET,
    StateStore,
    _OWNER_NONE,
)


@dataclass
class EngineCounters:
    guest_reads: int = 0          # 业务逻辑读请求次数
    guest_writes: int = 0         # 业务逻辑写请求次数（按目标块拆段后累计）
    read_failures: int = 0        # 业务读撞上故障的次数
    write_failures: int = 0       # 业务写撞上故障的次数
    migrated_blocks: int = 0      # 成功搬移的目标块数
    migration_failures: int = 0   # 搬移因源盘故障等原因失败的块数
    rmw_on_dst: int = 0           # 目标端半块读改写次数（按写段计）

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class Engine:
    def __init__(self, src: BlockDevice, dst: BlockDevice, store: StateStore) -> None:
        if src.size != dst.size == store.geometry.size:
            raise ValueError("源盘/目标盘/状态几何不一致")
        self.src = src
        self.dst = dst
        self.store = store
        self.D = dst.block_size
        self.S = src.block_size
        self.nblocks = store.geometry.nblocks
        self.locks = [threading.Lock() for _ in range(self.nblocks)]
        self.counters = EngineCounters()
        # 业务 IO 闸门：cutover 停机时关闭，所有业务 IO 在入口等待
        self.gate = threading.Event()
        self.gate.set()
        # 每搬完一个块的节流延迟（演示用，放大并发窗口）
        self.migrate_pause_s = 0.0
        # 崩溃注入：在第 N 个块的搬移事务中（MIGRATING 已落盘、数据未翻状态）硬退出
        self.crash_in_migration = None
        self._migrated_seq = 0
        # 策略 A（先全搬后切）挂的脏块通知钩子
        self.write_hook = None
        self.backfill_error: Exception | None = None

    # ------------------------------------------------------------------ #
    # 业务读写
    # ------------------------------------------------------------------ #
    def read(self, offset: int, length: int) -> bytes:
        self.gate.wait()
        if length == 0:
            return b""
        out = bytearray()
        for index, seg_off, seg_len in self._iter_segments(offset, length):
            with self.locks[index]:
                dev = self.dst if self.store.states[index] == ON_TARGET else self.src
                try:
                    out += dev.read_bytes(seg_off, seg_len)
                except DeviceIOError:
                    self.counters.read_failures += 1
                    raise
            self.counters.guest_reads += 1
        return bytes(out)

    def write(self, offset: int, data: bytes, owner: int) -> None:
        self.gate.wait()
        if owner >= _OWNER_NONE:
            raise ValueError(f"属主 id 必须 < {_OWNER_NONE}")
        pos = 0
        for index, seg_off, seg_len in self._iter_segments(offset, len(data)):
            seg = data[pos : pos + seg_len]
            pos += seg_len
            with self.locks[index]:
                state = self.store.states[index]
                dev = self.dst if state == ON_TARGET else self.src
                is_rmw = state == ON_TARGET and seg_len < self.D
                try:
                    if is_rmw:
                        # 目标端半块写：设备内部读改写，读回该块剩余字节
                        dev.write_bytes(seg_off, seg)
                    else:
                        dev.write_bytes(seg_off, seg)
                except DeviceIOError:
                    self.counters.write_failures += 1
                    raise
                if is_rmw:
                    self.counters.rmw_on_dst += 1
                # 最新写属主随写持久化
                self.store.set_owner(index, owner)
            self.counters.guest_writes += 1
            if self.write_hook is not None and state == ON_SOURCE:
                self.write_hook(index)

    def _iter_segments(self, offset: int, length: int):
        """把任意字节区间按目标块边界切成 (块号, 段偏移, 段长)。"""
        end = offset + length
        index = offset // self.D
        while index * self.D < end:
            seg_off = max(offset, index * self.D)
            seg_end = min(end, (index + 1) * self.D)
            yield index, seg_off, seg_end - seg_off
            index += 1

    # ------------------------------------------------------------------ #
    # 后台搬移（回填）
    # ------------------------------------------------------------------ #
    def migrate_block(self, index: int) -> bool:
        """搬移一个目标块。返回 True 表示本次完成搬移。"""
        lock = self.locks[index]
        with lock:
            if self.store.states[index] == ON_TARGET:
                return False
            owner = self.store.owners[index]
            # 瞬态先落盘：崩溃恢复时据此回滚重搬
            self.store.set_block_state(index, MIGRATING, owner)
            if self.crash_in_migration is not None:
                self._migrated_seq += 1
                if self._migrated_seq >= self.crash_in_migration:
                    os._exit(9)  # 故意在搬移事务中途硬退出，留下 MIGRATING 块
            try:
                off = index * self.D
                data = self.src.read_bytes(off, self.D)      # D/S 次源盘物理读
                self.dst.write_block(index, data)            # 1 次目标盘整块写
            except DeviceIOError as exc:
                self.counters.migration_failures += 1
                self.backfill_error = exc
                raise
            self.store.set_block_state(index, ON_TARGET, owner)
            self.counters.migrated_blocks += 1
            if self.migrate_pause_s:
                time.sleep(self.migrate_pause_s)
            return True

    def backfill(
        self,
        workers: int = 2,
        *,
        stop_event: threading.Event | None = None,
        crash_after_blocks: int | None = None,
    ) -> None:
        """并发回填 mark 范围内仍是 ON_SOURCE 的块。

        crash_after_blocks: 搬够这么多块后 os._exit 硬退出，
        用于演示崩溃恢复（日志已逐条 fsync）。
        """
        begin = self.store.mark_begin
        end = self.store.mark_end
        if begin < 0:
            raise RuntimeError("尚未标记搬移范围")
        cursor = begin
        cursor_lock = threading.Lock()

        def next_index() -> int | None:
            nonlocal cursor
            with cursor_lock:
                while cursor < end:
                    i = cursor
                    cursor += 1
                    if self.store.states[i] != ON_SOURCE:
                        continue
                    return i
                return None

        def worker() -> None:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return
                i = next_index()
                if i is None:
                    return
                try:
                    self.migrate_block(i)
                except DeviceIOError:
                    return  # 源端中断：结束线程，由上层处理恢复
                if (
                    crash_after_blocks is not None
                    and self.counters.migrated_blocks >= crash_after_blocks
                ):
                    os._exit(9)

        threads = [threading.Thread(target=worker, name=f"backfill-{k}") for k in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def wait_drained(self) -> None:
        """等待所有在途业务 IO 结束（停机 cutover 前调用）。

        块锁不提供"无持有者"查询，这里用顺序获取全部锁的方式形成栅栏：
        能拿到全部锁意味着没有任何业务 IO / 搬移在途。
        """
        for lk in self.locks:
            lk.acquire()
        for lk in self.locks:
            lk.release()

    def pause_io(self) -> None:
        self.gate.clear()
        self.wait_drained()

    def resume_io(self) -> None:
        self.gate.set()

    # ------------------------------------------------------------------ #
    # 崩溃恢复：MIGRATING 回滚为 ON_SOURCE，恢复后重搬
    # ------------------------------------------------------------------ #
    def recover(self) -> list[int]:
        rolled = self.store.inflight_blocks()
        for i in rolled:
            with self.locks[i]:
                self.store.set_block_state(i, ON_SOURCE, self.store.owners[i])
        return rolled

    def stats(self) -> dict:
        done, total = self.store.progress()
        return {
            "geometry": {
                "size": self.src.size,
                "src_block_size": self.S,
                "dst_block_size": self.D,
                "n_target_blocks": self.nblocks,
            },
            "progress": {"on_target": done, "total": total},
            "src": self.src.stats.as_dict(),
            "dst": self.dst.stats.as_dict(),
            "engine": self.counters.as_dict(),
            "mark_range": [self.store.mark_begin, self.store.mark_end],
            "owner_summary": self.store.owner_summary(),
            "journal": {
                "records": self.store.journal_records,
                "bytes": self.store.journal_bytes,
                "snapshots": self.store.snapshots_written,
            },
        }

    def close(self) -> None:
        self.store.close()
        self.src.close()
        self.dst.close()


class CopyFirstMigrator:
    """策略 A：先全搬后切。

    阶段 1（业务在线，写仍落源盘）：不翻状态，原始块逐块拷到目标盘，
    期间被写过的目标块记入 dirty 集合。
    停机阶段：暂停业务，重拷 dirty 块，然后一次性把全部块翻到 ON_TARGET，
    恢复业务。停机时间 = 重拷脏块的 IO 时间 + 状态翻转时间。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.dirty: set[int] = set()
        engine.write_hook = self._on_write

    def _on_write(self, index: int) -> None:
        self.dirty.add(index)

    def phase1_copy_all(self, workers: int = 2) -> None:
        eng = self.engine
        end = eng.store.mark_end
        begin = eng.store.mark_begin

        def worker(start: int) -> None:
            for i in range(begin + start, end, workers):
                try:
                    off = i * eng.D
                    eng.dst.write_block(i, eng.src.read_bytes(off, eng.D))
                except DeviceIOError:
                    return

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def cutover(self) -> float:
        """停机切换，返回实测停机秒数。"""
        eng = self.engine
        eng.pause_io()
        t0 = _now()
        try:
            # 重拷停机窗口开始前仍为脏的块
            for i in sorted(self.dirty):
                off = i * eng.D
                eng.dst.write_block(i, eng.src.read_bytes(off, eng.D))
            # 状态整体翻转（逐条落日志）
            for i in range(eng.store.mark_begin, eng.store.mark_end):
                if eng.store.states[i] != ON_TARGET:
                    eng.store.set_block_state(i, ON_TARGET, eng.store.owners[i])
        finally:
            t1 = _now()
            eng.resume_io()
        return t1 - t0


def _now() -> float:
    import time

    return time.monotonic()
