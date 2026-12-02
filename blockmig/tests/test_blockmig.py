"""核心正确性测试：RMW、并发不丢写、日志恢复、搬移协议、两策略。"""

import os
import shutil
import tempfile
import threading
import unittest

from blockmig.device import BlockDevice, DeviceIOError
from blockmig.engine import CopyFirstMigrator, Engine
from blockmig.state import (
    MIGRATING,
    ON_SOURCE,
    ON_TARGET,
    Geometry,
    StateCorruptionError,
    StateStore,
)
from blockmig.workload import LCG, Workload, pattern_bytes

SIZE = 1 << 18  # 256 KiB
SRC, DST = 4096, 16384
NB = SIZE // DST


def build(base, create=True):
    src = BlockDevice(os.path.join(base, "src.img"), SIZE, SRC, create=create)
    dst = BlockDevice(os.path.join(base, "dst.img"), SIZE, DST, create=create)
    geo = Geometry(SIZE, SRC, DST)
    store = StateStore(os.path.join(base, "state"), geo)
    return src, dst, store, Engine(src, dst, store)


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_rmw_partial_and_cross_block(self):
        dev = BlockDevice(os.path.join(self.d, "x.img"), SIZE, DST, create=True)
        dev.write_bytes(0, b"AAAA")                      # 半块写
        dev.write_bytes(DST - 2, b"BBBB")                # 跨块写
        self.assertEqual(dev.read_bytes(0, 4), b"AAAA")
        self.assertEqual(dev.read_bytes(DST - 2, 4), b"BBBB")
        # 未覆盖字节保持为 0
        self.assertEqual(dev.read_bytes(4, DST - 4 - 2), b"\x00" * (DST - 6))
        # 半块写 1 次 + 跨块写两端各 1 次 = 3 次读改写，每次含 1 次读
        self.assertEqual(dev.stats.rmw_writes, 3)
        self.assertEqual(dev.stats.writes, 3)
        self.assertEqual(dev.stats.rmw_reads, 3)
        # 读改写读 3 + 校验 read_bytes 的物理块读 4
        self.assertEqual(dev.stats.reads, 7)

    def test_fault_injection(self):
        dev = BlockDevice(os.path.join(self.d, "y.img"), SIZE, SRC, create=True)
        dev.inject_fault()
        with self.assertRaises(DeviceIOError):
            dev.read_block(0)
        with self.assertRaises(DeviceIOError):
            dev.write_block(0, b"\x00" * SRC)
        self.assertEqual(dev.stats.failed, 2)
        dev.clear_fault()
        dev.write_block(0, b"\x00" * SRC)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def _geo(self):
        return Geometry(SIZE, SRC, DST)

    def test_journal_replay_and_owner(self):
        s = StateStore(self.d, self._geo())
        s.mark_range(5, NB - 2)
        s.set_block_state(3, MIGRATING, 7)
        s.set_block_state(3, ON_TARGET, 7)
        s.set_owner(0, 9)
        s.close()

        s2 = StateStore(self.d, self._geo())
        self.assertEqual((s2.mark_begin, s2.mark_end), (5, NB - 2))
        self.assertEqual(s2.states[3], ON_TARGET)
        self.assertEqual(s2.owners[3], 7)
        self.assertEqual(s2.owners[0], 9)
        self.assertEqual(s2.states[0], ON_SOURCE)
        s2.close()

    def test_compaction_roundtrip(self):
        s = StateStore(self.d, self._geo())
        s.mark_range(0, NB)
        for i in range(NB):
            s.set_owner(i, (i % 3) + 1)
        self.assertGreaterEqual(s.snapshots_written, 1)
        # 最后一次压缩后可能又追加了不足阈值的记录，日志保持在阈值内
        self.assertLess(s.journal_records, max(16, NB // 2))
        s.close()
        s2 = StateStore(self.d, self._geo())
        self.assertEqual(s2.owners[2], 3)
        s2.set_owner(1, 42)
        self.assertGreaterEqual(s2.journal_records, 1)
        s2.close()
        s3 = StateStore(self.d, self._geo())
        self.assertEqual(s3.owners[1], 42)

    def test_torn_tail_truncation(self):
        s = StateStore(self.d, self._geo())
        s.set_owner(0, 5)
        s.set_owner(1, 6)
        s.close()
        with open(s.journal_path, "ab") as f:
            f.write(b"BMJ1\x02\x00\x08garbage")  # 伪造的坏尾巴
        s2 = StateStore(self.d, self._geo())
        self.assertEqual(s2.owners[0], 5)
        self.assertEqual(s2.owners[1], 6)
        self.assertEqual(os.path.getsize(s2.journal_path),
                         os.path.getsize(s.journal_path))  # 坏尾巴被截断

    def test_snapshot_corruption_detected(self):
        s = StateStore(self.d, self._geo())
        s.set_owner(0, 5)
        s.compact()
        s.close()
        with open(s.snap_path, "r+b") as f:
            f.seek(40)
            f.write(b"\xff\xff")
        with self.assertRaises(StateCorruptionError):
            StateStore(self.d, self._geo())


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_half_block_rmw_routes_to_dst(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        store.set_block_state(0, ON_TARGET, 0)
        store.set_block_state(1, ON_TARGET, 0)
        eng.write(4096, b"RM" * 2048, owner=1)
        self.assertEqual(store.owners[0], 1)
        # 跨块覆盖写：两端都非整块
        payload = bytes((i * 13 + 1) & 0xFF for i in range(DST + 2048 - 12288))
        eng.write(12288, payload, owner=2)
        self.assertEqual(eng.read(12288, len(payload)), payload)
        self.assertEqual(eng.read(0, 4096), b"\x00" * 4096)
        # 1 次半块 + 跨块写的 2 个部分块 = 3 次目标端读改写
        self.assertEqual(dst.stats.rmw_reads, 3)
        self.assertEqual(eng.counters.rmw_on_dst, 3)
        # 第二笔写同时覆盖块 0 和块 1，两块最新属主都更新为 2
        self.assertEqual(store.owners[0], 2)
        self.assertEqual(store.owners[1], 2)
        eng.close()

    def test_concurrent_writes_never_lost(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        wl = Workload(eng, seed=42)
        stop = threading.Event()

        def writer():
            rng = LCG(99)
            while not stop.is_set():
                off, length, seed, owner = wl.make_record(rng)
                eng.write(off, pattern_bytes(seed, length), owner)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        for t in threads:
            t.start()
        eng.backfill(workers=3)
        stop.set()
        for t in threads:
            t.join()
        self.assertEqual(store.progress(), (NB, NB))
        # 业务写全部成功（无故障注入）
        self.assertEqual(eng.counters.write_failures, 0)
        eng.close()

    def test_recover_rolls_back_migrating(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        store.set_block_state(2, MIGRATING, 3)
        store.close()
        src.close(); dst.close()

        src, dst, store, eng = build(self.d, create=False)
        rolled = eng.recover()
        self.assertEqual(rolled, [2])
        self.assertEqual(store.states[2], ON_SOURCE)
        self.assertEqual(store.owners[2], 3)
        eng.backfill(workers=2)
        self.assertEqual(store.progress(), (NB, NB))
        eng.close()

    def test_copyfirst_cutover_and_verify(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        wl = Workload(eng, seed=7)
        mig = CopyFirstMigrator(eng)
        bt = threading.Thread(target=mig.phase1_copy_all, kwargs={"workers": 2})
        bt.start()
        wl.run(150)
        bt.join()
        downtime = mig.cutover()
        self.assertGreaterEqual(downtime, 0.0)
        self.assertEqual(store.progress(), (NB, NB))
        self.assertTrue(wl.verify_full_volume()["ok"])
        eng.close()

    def test_perblock_full_workload_verify(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        wl = Workload(eng, seed=11)
        bt = threading.Thread(target=eng.backfill, kwargs={"workers": 2})
        bt.start()
        wl.run(200)
        bt.join()
        self.assertEqual(store.progress(), (NB, NB))
        self.assertTrue(wl.verify_full_volume()["ok"])
        eng.close()

    def test_owner_persists_across_restart(self):
        src, dst, store, eng = build(self.d)
        store.mark_range(0, NB)
        for i in range(NB):
            eng.write(i * DST + 10, b"z" * 100, owner=(i % 16) + 1)
        before = list(store.owners)
        eng.close()
        src2, dst2, store2, eng2 = build(self.d, create=False)
        self.assertEqual(list(store2.owners), before)
        self.assertEqual(len(set(store2.owners)), 16)
        eng2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
