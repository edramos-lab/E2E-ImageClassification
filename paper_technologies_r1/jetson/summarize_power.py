#!/usr/bin/env python3
"""Summarise a run of power_modes.sh or int8_locked.sh. usage: summarize_power.py RUN_DIR  -> RUN_DIR/summary.csv
As in the paper: power = mean VDD_IN over the 1 s samples of a whole benchmark with GPU load above 50 %,
energy per image = that power / throughput of the 30 s continuous run; idle = mean of the 30 s idle log.
tegrastats fields (GR3D_FREQ %, tj@C, VDD_IN current/average in mW; the current value is used):
https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html"""
import csv, glob, json, os, re, statistics, sys


def parse_line(line):
    gpu = re.search(r"\bGR3D_FREQ (\d+)%", line)
    tj = re.search(r"\btj@([\d.]+)C", line)
    power = re.search(r"\bVDD_IN (\d+)(?:mW)?/(\d+)(?:mW)?", line)
    ram = re.search(r"\bRAM (\d+)/(\d+)MB", line)
    stamp = re.match(r"\d\d-\d\d-\d{4} \d\d:\d\d:\d\d", line)
    if not (gpu and tj and power):
        return None
    return dict(time=stamp.group(0) if stamp else "", gr3d_pct=int(gpu.group(1)), tj_c=float(tj.group(1)),
                vdd_in_w=int(power.group(1)) / 1000, ram_mb=int(ram.group(1)) if ram else None)


def read_log(path):
    if not os.path.exists(path):
        return []
    return [r for r in map(parse_line, open(path, errors="replace")) if r]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, errors="replace") if line.startswith("{")]


def engine_rows(folder):
    recs = read_jsonl(f"{folder}/results.jsonl")
    idle = [r["vdd_in_w"] for r in read_log(f"{folder}/tegrastats_idle.log")]
    idle = statistics.mean(idle) if idle else None
    extra = {}
    for r in recs:
        e = extra.setdefault((r["model"], r["prec"]), {})
        if "eval_acc" in r:
            e.update(correct=r["correct"], agree_pt=r["agree_pt_fp32"])
        if "precision_mentions" in r:
            e.update(int8_layers=r["precision_mentions"]["Int8"], layers=r["layers"])
    for r in (r for r in recs if "mean_ms" in r):
        log = read_log(f"{folder}/tegrastats_{r['model']}_{r['prec']}.log")
        busy = [s["vdd_in_w"] for s in log if s["gr3d_pct"] > 50]
        fps = r.get("sustained_fps")
        row = dict(mode=os.path.basename(folder) if "mode_" in os.path.basename(folder) else "", model=r["model"], prec=r["prec"],
                   mean_ms=r["mean_ms"], std_ms=r["std_ms"], p99_ms=r["p99_ms"], fps=r["fps"], sustained_fps=fps,
                   samples=len(busy), idle_w=round(idle, 2) if idle is not None else None,
                   tj_max_c=max((s["tj_c"] for s in log), default=None),
                   ram_max_mb=max((s["ram_mb"] for s in log if s["ram_mb"]), default=None))
        if busy and fps:
            p = statistics.mean(busy)
            row.update(power_w=round(p, 2), power_std_w=round(statistics.pstdev(busy), 2), energy_mj=round(1000 * p / fps, 1))
            if idle is not None:
                row["energy_over_idle_mj"] = round(1000 * (p - idle) / fps, 1)
        row.update(extra.get((r["model"], r["prec"]), {}))
        yield row


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)


def main(run):
    folders = sorted(glob.glob(os.path.join(glob.escape(run), "mode_*"))) or [run]
    rows = [row for d in folders for row in engine_rows(d)]
    fields = ("mode model prec mean_ms std_ms p99_ms fps sustained_fps power_w power_std_w samples idle_w energy_mj "
              "energy_over_idle_mj tj_max_c ram_max_mb correct agree_pt int8_layers layers").split()
    write_csv(f"{run}/summary.csv", rows, fields)
    print(open(f"{run}/summary.csv").read(), end="")
    windows = read_jsonl(f"{run}/long/windows.jsonl")
    if windows:
        seconds = read_log(f"{run}/long/tegrastats_long.log")
        write_csv(f"{run}/long_windows.csv", windows, list(windows[0]))
        write_csv(f"{run}/long_per_second.csv", seconds, ["time", "gr3d_pct", "tj_c", "vdd_in_w", "ram_mb"])
        fps = [w["fps"] for w in windows if w["dt_s"] >= 9] or [w["fps"] for w in windows]
        print(f"long run: {windows[-1]['t_s']} s, {len(windows)} windows, FPS first {fps[0]} min {min(fps)} max {max(fps)} "
              f"last {fps[-1]}, tj max {max((s['tj_c'] for s in seconds), default=None)} C")
    if not rows:
        sys.exit("no benchmark results found")


if __name__ == "__main__":
    main(sys.argv[1])
