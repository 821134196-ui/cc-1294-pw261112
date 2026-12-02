"""演示驱动：半块读改写、并发回填、源端中断恢复、崩溃恢复、两策略对照。

用法：
    python -m blockmig.demo unit                 # 半块/跨块读改写单元演示
    python -m blockmig.demo perblock  <目录>     # 策略B：按块接管
    python -m blockmig.demo copyfirst <目录>     # 策略A：先全搬后切
    python -m blockmig.demo fault     <目录>     # 源端中断与恢复（按块接管）
    python -m blockmig.demo crash-run <目录>     # 子进程：搬移中硬崩溃
    python -m blockmig.demo crash-resume <目录>  # 父进程：重建状态并恢复
    python -m blockmig.demo compare  <目录>      # 两策略对照并出报告
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

from .device import BlockDevice, DeviceIOError
from .engine import CopyFirstMigrator, Engine
from .state import Geometry, ON_SOURCE, ON_TARGET, StateStore
from .workload import Workload

DEFAULT = dict(size=1 << 20, src_bs=4096, dst_bs=16384, writes=400,
               seed=20261203, migrate_pause_s=0.02)
CRASH = dict(size=1 << 18, src_bs=4096, dst_bs=16384, writes=120,
             seed=777, migrate_pause_s=0.01)


# ---------------------------------------------------------------------- #
# 装配
# ---------------------------------------------------------------------- #
def build(d: str, cfg: dict, *, create: bool, read_latency: float = 0.001):
    os.makedirs(d, exist_ok=True)
    src = BlockDevice(os.path.join(d, "src.img"), cfg["size"], cfg["src_bs"],
                      create=create, read_latency_s=read_latency)
    dst = BlockDevice(os.path.join(d, "dst.img"), cfg["size"], cfg["dst_bs"],
                      create=create, read_latency_s=read_latency)
    geo = Geometry(cfg["size"], cfg["src_bs"], cfg["dst_bs"])
    store = StateStore(os.path.join(d, "state"), geo)
    eng = Engine(src, dst, store)
    eng.migrate_pause_s = cfg.get("migrate_pause_s", 0.0)
    return src, dst, store, eng


def snapshot_stats(eng: Engine) -> dict:
    return {
        "src": dict(eng.src.stats.as_dict()),
        "dst": dict(eng.dst.stats.as_dict()),
        "engine": dict(eng.counters.as_dict()),
    }


def delta(after: dict, before: dict) -> dict:
    out = {}
    for dev in ("src", "dst", "engine"):
        out[dev] = {k: after[dev][k] - before[dev].get(k, 0) for k in after[dev]}
    return out


# ---------------------------------------------------------------------- #
# 策略 B：按块接管（零计划停机）
# ---------------------------------------------------------------------- #
def run_perblock(d: str, cfg: dict, *, fault: bool = False) -> dict:
    src, dst, store, eng = build(d, cfg, create=True)
    wl = Workload(eng, cfg["seed"], journal_path=os.path.join(d, "workload.journal"))
    store.mark_range(0, eng.nblocks)
    start = snapshot_stats(eng)
    t0 = time.monotonic()

    fault_window = {"fail_during": None, "seconds": 0.0}
    if fault:
        def fault_schedule():
            while store.progress()[0] < eng.nblocks // 3:
                time.sleep(0.005)
            before = snapshot_stats(eng)
            src.inject_fault()
            f0 = time.monotonic()
            time.sleep(0.15)  # 源端中断窗口
            src.clear_fault()
            fault_window["seconds"] = time.monotonic() - f0
            fault_window["fail_during"] = delta(snapshot_stats(eng), before)

        threading.Thread(target=fault_schedule, daemon=True).start()

    bt = threading.Thread(target=eng.backfill, kwargs={"workers": 2})
    bt.start()
    wl.run(cfg["writes"])
    bt.join()

    if fault:
        # 故障期间失败的搬移块再跑一轮回填
        eng.backfill(workers=2)
    elapsed = time.monotonic() - t0
    window = delta(snapshot_stats(eng), start)

    pre_verify = snapshot_stats(eng)
    verify = wl.verify_full_volume()
    verify_io = delta(snapshot_stats(eng), pre_verify)
    done, total = store.progress()
    metrics = {
        "strategy": "per-block takeover" + (" (+source fault)" if fault else ""),
        "geometry": {
            "n_target_blocks": total,
            "dst_over_src": cfg["dst_bs"] // cfg["src_bs"],
        },
        "planned_downtime_s": 0.0,
        "elapsed_s": round(elapsed, 4),
        "blocks_on_target": done,
        "blocks_total": total,
        "window_io": window,
        "fault_window_s": round(fault_window["seconds"], 4),
        "fault_window_io": fault_window["fail_during"],
        "guest_write_failures": eng.counters.write_failures,
        "guest_read_failures": eng.counters.read_failures,
        "migration_failures": eng.counters.migration_failures,
        "verify": verify,
        "verify_io": verify_io,
        "owner_summary": store.owner_summary(),
        "journal": {"records": store.journal_records,
                    "snapshots": store.snapshots_written},
    }
    eng.close()
    wl.close()
    return metrics


# ---------------------------------------------------------------------- #
# 策略 A：先全搬后切
# ---------------------------------------------------------------------- #
def run_copyfirst(d: str, cfg: dict) -> dict:
    src, dst, store, eng = build(d, cfg, create=True)
    wl = Workload(eng, cfg["seed"], journal_path=os.path.join(d, "workload.journal"))
    store.mark_range(0, eng.nblocks)
    mig = CopyFirstMigrator(eng)
    start = snapshot_stats(eng)
    t0 = time.monotonic()

    bt = threading.Thread(target=mig.phase1_copy_all, kwargs={"workers": 2})
    bt.start()
    wl.run(cfg["writes"])          # 阶段1期间写仍全部落源盘
    bt.join()

    n_dirty = len(mig.dirty)
    pre_cut = snapshot_stats(eng)
    measured_downtime = mig.cutover()
    cut_io = delta(snapshot_stats(eng), pre_cut)
    elapsed = time.monotonic() - t0

    # 停机模型值：脏块重拷 = 每块 D/S 次源盘读（含读延迟）+ 目标写
    modeled = n_dirty * (eng.D / eng.S) * src.read_latency_s
    window = delta(snapshot_stats(eng), start)

    pre_verify = snapshot_stats(eng)
    verify = wl.verify_full_volume()
    verify_io = delta(snapshot_stats(eng), pre_verify)
    done, total = store.progress()
    metrics = {
        "strategy": "copy-all-then-cutover",
        "geometry": {
            "n_target_blocks": total,
            "dst_over_src": cfg["dst_bs"] // cfg["src_bs"],
        },
        "planned_downtime_s": round(measured_downtime, 4),
        "modeled_downtime_s": round(modeled, 4),
        "elapsed_s": round(elapsed, 4),
        "dirty_blocks_recopied": n_dirty,
        "cutover_io": cut_io,
        "blocks_on_target": done,
        "blocks_total": total,
        "window_io": window,
        "guest_write_failures": eng.counters.write_failures,
        "guest_read_failures": eng.counters.read_failures,
        "verify": verify,
        "verify_io": verify_io,
        "owner_summary": store.owner_summary(),
    }
    eng.close()
    wl.close()
    return metrics


# ---------------------------------------------------------------------- #
# 崩溃恢复
# ---------------------------------------------------------------------- #
def crash_run(d: str, cfg: dict, crash_after: int) -> None:
    src, dst, store, eng = build(d, cfg, create=True)
    wl = Workload(eng, cfg["seed"], journal_path=os.path.join(d, "workload.journal"))
    store.mark_range(0, eng.nblocks)
    # 在第 crash_after 个搬移事务内部硬崩溃：该块 MIGRATING 已落盘、未翻状态
    eng.crash_in_migration = crash_after
    bt = threading.Thread(target=eng.backfill, kwargs={"workers": 2})
    bt.start()
    wl.run(cfg["writes"])
    bt.join()  # 正常不会到这里：到点 os._exit(9)


def crash_resume(d: str, cfg: dict) -> dict:
    src, dst, store, eng = build(d, cfg, create=False)
    rolled = eng.recover()  # MIGRATING -> ON_SOURCE
    wl = Workload(eng, cfg["seed"])
    journal = os.path.join(d, "workload.journal")
    # 重做 WAL 全部写意图（覆盖写幂等，含崩溃时未完成的写）
    replayed = wl.replay_journal(journal)
    # 回填剩余 ON_SOURCE 块，使整卷都在目标盘
    eng.backfill(workers=2)
    # 以 WAL 记录顺序重建参考镜像并整卷校验
    with open(journal, "rb") as f:
        blob = f.read()
    from blockmig.workload import _REC_RAW, _unpack_rec
    records = [_unpack_rec(blob, p) for p in range(0, len(blob), _REC_RAW.size)]
    verify = wl.verify_full_volume(records)
    done, total = store.progress()
    metrics = {
        "strategy": "crash recovery (per-block)",
        "rolled_back_migrating_blocks": rolled,
        "replayed_writes": replayed,
        "blocks_on_target": done,
        "blocks_total": total,
        "verify": verify,
        "owner_summary": store.owner_summary(),
        "journal": {"records": store.journal_records,
                    "snapshots": store.snapshots_written},
        "src_io": src.stats.as_dict(),
        "dst_io": dst.stats.as_dict(),
    }
    eng.close()
    wl.close()
    return metrics


# ---------------------------------------------------------------------- #
# 读改写单元演示
# ---------------------------------------------------------------------- #
def unit_demo(d: str) -> dict:
    cfg = dict(size=1 << 16, src_bs=4096, dst_bs=16384, writes=0, seed=1)
    src, dst, store, eng = build(d, cfg, create=True)
    store.mark_range(0, eng.nblocks)
    # 直接把 0、1 两块标记为已搬移，使写走目标盘
    store.set_block_state(0, ON_TARGET, 0)
    store.set_block_state(1, ON_TARGET, 0)

    # 1) 半块写：块 0 内偏移 4096，写 4096 字节（块的 1/4 对齐，非整块）
    eng.write(4096, b"RM" * 2048, owner=1)
    half = dict(dst.stats.as_dict())

    # 2) 跨目标块覆盖写：从块0偏移12288 写到块1偏移2048，两端都非整块
    data = bytes(((i * 7 + 3) & 0xFF) for i in range(16384 + 2048 - 12288))
    eng.write(12288, data, owner=2)
    cross = dst.stats.as_dict()

    # 校验剩余字节未被破坏（块0开头 4096 字节仍为 0，块1尾部完好）
    head = eng.read(0, 4096)
    back = eng.read(12288, len(data))
    ok = head == b"\x00" * 4096 and back == data
    metrics = {
        "half_block_write_rmw_reads": half["rmw_reads"],
        "cross_block_write_total_rmw_reads": cross["rmw_reads"],
        "remaining_bytes_intact": ok,
        "dst_stats": cross,
    }
    eng.close()
    return metrics


# ---------------------------------------------------------------------- #
# 报告
# ---------------------------------------------------------------------- #
def read_amp_lines(m: dict) -> dict:
    w = m["window_io"]
    ideal = m["geometry"]["n_target_blocks"] * m["geometry"]["dst_over_src"]
    src_reads = w["src"]["reads"]
    dst_rmw = w["dst"]["rmw_reads"]
    return {
        "ideal_one_copy_src_reads": ideal,
        "src_physical_reads": src_reads,
        "dst_rmw_reads": dst_rmw,
        "total_extra_reads_vs_ideal": src_reads + dst_rmw - ideal,
        "migration_read_amp": round(src_reads / ideal, 3),
    }


def render_report(rows: list[dict], path: str) -> None:
    lines = ["# 块设备搬移：两策略对照报告", ""]
    lines.append("几何：卷 1 MiB；源盘块 4096 B；目标盘块 16384 B（64 个目标块）；"
                 "400 次确定性混合写（含半块/跨块/非对齐），物理读延迟 1 ms。")
    lines.append("")
    header = ("| 指标 | 先全搬后切 | 按块接管 | 按块接管+源端中断 |")
    sep = "|---|---|---|---|"
    lines += [header, sep]

    a, b, f = rows

    def row(name, key, fn=lambda m, k: m.get(k, "—")):
        lines.append(f"| {name} | {fn(a, key)} | {fn(b, key)} | {fn(f, key)} |")

    row("计划停机时间 (s)", "planned_downtime_s")
    row("源端故障窗口 (s)", "fault_window_s")
    row("故障窗口内不可用 IO", None,
        lambda m, k: (m.get("fault_window_io") or {}).get("engine", {}).get("write_failures", 0))
    row("脏块重拷数", "dirty_blocks_recopied",
        lambda m, k: m.get(k, 0))
    for k in ("ideal_one_copy_src_reads", "src_physical_reads", "dst_rmw_reads",
              "total_extra_reads_vs_ideal", "migration_read_amp"):
        row(k, k, lambda m, kk: read_amp_lines(m)[kk])
    row("源盘物理写", None, lambda m, k: m["window_io"]["src"]["writes"])
    row("目标盘物理写", None, lambda m, k: m["window_io"]["dst"]["writes"])
    row("业务写失败次数", "guest_write_failures")
    row("搬移失败块次数", "migration_failures")
    row("全量校验", None, lambda m, k: "PASS" if m["verify"]["ok"] else "FAIL")
    ideal_txt = read_amp_lines(a)["ideal_one_copy_src_reads"]
    lines += [
        "",
        "## 口径说明",
        "- 计划停机：策略A 在 cutover 内暂停全部业务 IO 的实测墙钟时间；"
        "策略B 无计划停机（业务始终可用，仅源端故障窗口内未搬移块短暂不可写）。",
        f"- ideal_one_copy_src_reads：整卷理论最少搬移读 = 目标块数 × (D/S) = {ideal_txt} 次源盘物理读。",
        "- migration_read_amp = 实际源盘物理读 / 理论最少搬移读；超出 1 的部分来自"
        "回填期间业务在源盘的半块读改写，以及策略A 的脏块二次重拷。",
        "- dst_rmw_reads：目标盘半块/跨块写触发的读改写读，是粗粒度目标盘的写入税。",
        "- 全量校验本身产生的读单列在 verify_io，不计入搬移窗口。",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(prog="blockmig.demo")
    ap.add_argument("cmd", choices=[
        "unit", "perblock", "copyfirst", "fault",
        "crash-run", "crash-resume", "compare"])
    ap.add_argument("dir", nargs="?", default=os.path.join(os.getcwd(), "data", "demo"))
    ap.add_argument("--crash-after", type=int, default=8)
    args = ap.parse_args()

    if args.cmd == "unit":
        print(json.dumps(unit_demo(args.dir), indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "perblock":
        m = run_perblock(args.dir, DEFAULT)
    elif args.cmd == "copyfirst":
        m = run_copyfirst(args.dir, DEFAULT)
    elif args.cmd == "fault":
        m = run_perblock(args.dir, DEFAULT, fault=True)
    elif args.cmd == "crash-run":
        crash_run(args.dir, CRASH, args.crash_after)
        return 0
    elif args.cmd == "crash-resume":
        m = crash_resume(args.dir, CRASH)
    else:  # compare
        a = run_copyfirst(os.path.join(args.dir, "A"), DEFAULT)
        b = run_perblock(os.path.join(args.dir, "B"), DEFAULT)
        f = run_perblock(os.path.join(args.dir, "F"), DEFAULT, fault=True)
        rows = [a, b, f]
        for m in rows:
            m.update(read_amp_lines(m))
        render_report(rows, os.path.join(args.dir, "REPORT.md"))
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"\n报告已写入 {os.path.join(args.dir, 'REPORT.md')}")
        return 0
    print(json.dumps(m, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
