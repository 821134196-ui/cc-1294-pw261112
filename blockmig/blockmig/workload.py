"""确定性业务负载与全量校验。

负载每次写的 (偏移, 长度, 属主, 数据种子) 全部由确定性 PRNG 生成，并以
定长记录写入负载日志；崩溃恢复后用同一个日志在新进程里重做这些写，
再与纯函数重建的参考缓冲逐字节比对。

写长度刻意取半块、跨块、非对齐，用来压测目标端读改写。
"""

from __future__ import annotations

import os
import struct
from typing import Callable

from .device import DeviceIOError

_REC = struct.Struct(">QIIQH")  # offset, length, seed_hi32, seed_lo32, owner
_REC_RAW = struct.Struct(">QIIQH")


def _pack_rec(offset, length, data_seed, owner):
    return _REC_RAW.pack(offset, length, 0, data_seed, owner)


def _unpack_rec(blob, pos):
    offset, length, _hi, data_seed, owner = _REC_RAW.unpack_from(blob, pos)
    return offset, length, data_seed, owner


class LCG:
    """确定性 PRNG（与具体 Python 版本无关，便于跨进程复现）。"""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next(self) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.state

    def below(self, n: int) -> int:
        return self.next() % n


def pattern_bytes(seed: int, length: int) -> bytes:
    """由写种子确定性生成数据内容。"""
    x = seed & 0xFFFFFFFF
    out = bytearray(length)
    for i in range(length):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = x & 0xFF
    return bytes(out)


class Workload:
    def __init__(
        self,
        engine,
        seed: int,
        *,
        owner_count: int = 16,
        max_len: int | None = None,
        journal_path: str | None = None,
    ) -> None:
        self.engine = engine
        self.seed = seed
        self.owner_count = owner_count
        # 默认写长覆盖 1 字节 ~ 约 2.5 个目标块，保证大量半块/跨块写
        self.max_len = max_len or engine.D * 5 // 2
        self.journal_path = journal_path
        self.records: list[tuple[int, int, int, int]] = []
        self.failed_writes: list[tuple[int, int, int, int]] = []
        if journal_path:
            self._jfd = os.open(
                journal_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600
            )
        else:
            self._jfd = None

    # ------------------------------------------------------------------ #
    def make_record(self, rng: LCG) -> tuple[int, int, int, int]:
        length = 1 + rng.below(self.max_len)
        offset = rng.below(self.engine.src.size - length + 1)
        owner = 1 + rng.below(self.owner_count)
        data_seed = rng.next()
        return offset, length, data_seed, owner

    def run(self, n_writes: int, *, on_fault: Callable[[], None] | None = None) -> None:
        rng = LCG(self.seed)
        for _ in range(n_writes):
            rec = self.make_record(rng)
            offset, length, data_seed, owner = rec
            # write-ahead：写意图先落盘，再做数据写。崩溃后日志里可能有
            # 数据写未完成的记录，重放是幂等覆盖写，重做即可。
            if self._jfd is not None:
                os.write(self._jfd, _pack_rec(offset, length, data_seed, owner))
                os.fsync(self._jfd)
            try:
                self.engine.write(offset, pattern_bytes(data_seed, length), owner)
            except DeviceIOError:
                # 源端中断期：未搬移块上的写确实不可用，记录后继续。
                # 意图已在日志中，恢复时会重做。
                self.failed_writes.append(rec)
                if on_fault is not None:
                    on_fault()
                continue
            self.records.append(rec)
        if self._jfd is not None:
            os.fsync(self._jfd)

    def replay_journal(self, path: str) -> int:
        """重做日志里的全部写（崩溃恢复后在新进程调用）。"""
        with open(path, "rb") as f:
            blob = f.read()
        n = 0
        for pos in range(0, len(blob), _REC_RAW.size):
            offset, length, data_seed, owner = _unpack_rec(blob, pos)
            self.engine.write(offset, pattern_bytes(data_seed, length), owner)
            n += 1
        return n

    # ------------------------------------------------------------------ #
    def expected_image(self, volume_size: int, records: list[tuple[int, int, int, int]]) -> bytes:
        """按记录顺序重放到参考缓冲，得到应有的卷内容。"""
        buf = bytearray(volume_size)
        for offset, length, data_seed, _owner in records:
            buf[offset : offset + length] = pattern_bytes(data_seed, length)
        return bytes(buf)

    def verify_full_volume(self, records: list[tuple[int, int, int, int]] | None = None) -> dict:
        """整卷读回，与参考缓冲逐字节比对。"""
        if records is None:
            records = self.records
        expected = self.expected_image(self.engine.src.size, records)
        actual = self.engine.read(0, self.engine.src.size)
        mismatches = [
            i for i in range(len(expected)) if expected[i] != actual[i]
        ]
        first = mismatches[0] if mismatches else -1
        return {
            "volume_size": len(expected),
            "mismatches": len(mismatches),
            "first_mismatch": first,
            "ok": not mismatches,
        }

    def close(self) -> None:
        if self._jfd is not None:
            os.close(self._jfd)
            self._jfd = None
