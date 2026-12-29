"""C8. Condenses the Jetson sessions of December 2026 (locked models, seed 42).
  int8/          int8_and_fp16.csv: one row per engine; int8_against_fp16.csv: change in latency, energy, and predictions by model
  power_modes/   power_modes.csv: one row per mode and engine; change_with_mode.csv: 15 W and 25 W against MAXN_SUPER; long_windows.csv, long_per_second.csv: the continuous run; long_run.json: its summary;
                 clocks.csv: clocks of the GPU, the CPU, and the memory every 15 s during the session, from the monitoring of the device; clocks_by_hour.csv: the same by hour from 26 November to 26 December
                 The modes are compared with the continuous run of 30 s of each engine (continuous_ms, time_factor), from which power and energy also come. The timed block (mean_ms, timed_block_factor) starts while the
                 clock of the GPU is still rising from its value at rest, because this session ran with the clocks managed by the device; in the fastest engine it takes only two seconds (PROTOCOL.md, amendment 20).
  prototype/     stages.csv: time of each stage of a request by path and backend; by_image_size.csv: total time of the nine images of 2560x1920 px and of the 316 of 1024x768 px;
                 agreement.csv: predictions against PyTorch; requests_<run>.csv: every request
Usage: python c8_jetson_december.py <folder with the raw sessions: int8/, power_modes/, prototype/> <output folder>. A session that is missing is skipped."""
import datetime, glob, json, os, sys
import pandas as pd
S, O = sys.argv[1:3]; NAME = {'deit_u17': 'deit3_base_patch16_224'}; ORDER = ['efficientvit_b0', 'efficientnet_b0', 'xception41', 'swin_tiny_patch4_window7_224', 'inception_v4', 'nextvit_base', 'convnextv2_tiny', 'deit3_base_patch16_224']
pct = lambda a, b: round(100 * (a / b - 1), 1)


def table(p):
    t = pd.read_csv(p); t['model'] = t.model.replace(NAME); assert set(t.model) == set(ORDER), sorted(set(ORDER) - set(t.model)); return t.sort_values(['model', 'prec'], key=lambda c: c.map(ORDER.index) if c.name == 'model' else c)


def monitor(p):
    """answers of the monitoring of the device (one line of JSON and one line '#200 <query>' for each metric) -> one column per metric; times are those of the device (EST)"""
    L = open(p).read().split('\n'); name = {'jetson_gpu_freq_hertz': 'gpu_mhz', 'min(jetson_cpu_freq_hertz)': 'cpu_min_mhz', 'max(jetson_cpu_freq_hertz)': 'cpu_max_mhz', 'jetson_emc_freq_hertz': 'memory_mhz', 'jetson_gpu_usage_percent': 'gpu_pct', 'jetson_power_total_watts': 'power_w'}
    d = {name[b[5:]]: {int(t): float(v) for t, v in json.loads(a)['data']['result'][0]['values']} for a, b in zip(L, L[1:]) if a.startswith('{') and b.startswith('#200 ')}
    t = pd.DataFrame({k: pd.Series(v) for k, v in d.items()}).sort_index(); mhz = [c for c in t if c.endswith('_mhz')]; t[mhz] = (t[mhz] / 1e6).round(0); t.insert(0, 'time', [datetime.datetime.fromtimestamp(i, datetime.timezone(datetime.timedelta(hours=-5))).strftime('%Y-%m-%d %H:%M:%S') for i in t.index]); return t


def lines(p): return [json.loads(l) for l in open(p) if l.startswith('{')]


if os.path.isdir(f'{S}/int8'):
    os.makedirs(f'{O}/int8', exist_ok=True); t = table(f'{S}/int8/summary.csv').drop(columns='mode'); assert len(t) == 16 and not t[['mean_ms', 'energy_mj', 'correct', 'agree_pt']].isna().any().any()
    size = {NAME.get(r['model'], r['model']): r['plan_mb'] for r in lines(f'{S}/int8/results.jsonl') if 'plan_mb' in r and r['prec'] == 'int8'}; t['engine_mb'] = [size[m] if p == 'int8' else None for m, p in zip(t.model, t.prec)]; t.to_csv(f'{O}/int8/int8_and_fp16.csv', index=False)
    a, b = (t[t.prec == p].set_index('model') for p in ('int8', 'fp16')); rows = []
    for m in ORDER:
        i, f = a.loc[m], b.loc[m]; rows.append(dict(model=m, int8_layers=int(i.int8_layers), layers=int(i.layers), share_int8=round(100 * i.int8_layers / i.layers, 1), correct_fp16=int(f.correct), correct_int8=int(i.correct), agree_fp16=round(100 * f.agree_pt, 2), agree_int8=round(100 * i.agree_pt, 2),
            changed_int8=round(325 * (1 - i.agree_pt)), latency_fp16=f.mean_ms, latency_int8=i.mean_ms, latency_change=pct(i.mean_ms, f.mean_ms), power_fp16=f.power_w, power_int8=i.power_w, energy_fp16=f.energy_mj, energy_int8=i.energy_mj, energy_change=pct(i.energy_mj, f.energy_mj), idle_w=i.idle_w))
    pd.DataFrame(rows).to_csv(f'{O}/int8/int8_against_fp16.csv', index=False); print(pd.DataFrame(rows).to_string(index=False)); assert t.idle_w.nunique() == 1

if os.path.isdir(f'{S}/power_modes'):
    os.makedirs(f'{O}/power_modes', exist_ok=True); t = table(f'{S}/power_modes/summary.csv'); t['mode'] = t['mode'].str.replace(r'^mode_\d+_', '', regex=True); assert set(t['mode']) == {'15W', '25W', 'MAXN_SUPER'} and not t.groupby(['mode', 'model', 'prec']).size().gt(1).any(); t = t.drop(columns=['correct', 'agree_pt', 'int8_layers', 'layers']); t.insert(t.columns.get_loc('sustained_fps') + 1, 'continuous_ms', (1000 / t.sustained_fps).round(3)); t.to_csv(f'{O}/power_modes/power_modes.csv', index=False)
    k = t.set_index(['mode', 'model', 'prec']); rows = []
    for (mode, m, p), r in k.iterrows():
        if mode != 'MAXN_SUPER' and ('MAXN_SUPER', m, p) in k.index: q = k.loc[('MAXN_SUPER', m, p)]; rows.append(dict(mode=mode, model=m, prec=p, time_factor=round(q.sustained_fps / r.sustained_fps, 3), timed_block_factor=round(r.mean_ms / q.mean_ms, 3), power_change=pct(r.power_w, q.power_w), energy_change=pct(r.power_w / r.sustained_fps, q.power_w / q.sustained_fps), energy_over_idle_change=pct((r.power_w - r.idle_w) / r.sustained_fps, (q.power_w - q.idle_w) / q.sustained_fps)))
    pd.DataFrame(rows).to_csv(f'{O}/power_modes/change_with_mode.csv', index=False)
    w, s = pd.read_csv(f'{S}/power_modes/long_windows.csv'), pd.read_csv(f'{S}/power_modes/long_per_second.csv'); w.to_csv(f'{O}/power_modes/long_windows.csv', index=False); s.to_csv(f'{O}/power_modes/long_per_second.csv', index=False)
    f = w[w.dt_s >= .9 * w.dt_s.median()]; busy = s[s.gr3d_pct > 50]; n = len(busy) // 6; first, last = busy.iloc[:n], busy.iloc[-n:]
    J = dict(minutes=round(w.t_s.iloc[-1] / 60, 1), windows=len(w), window_s=round(float(w.dt_s.median()), 1), fps_min=float(f.fps.min()), fps_max=float(f.fps.max()), fps_first=float(f.fps.iloc[0]), fps_last=float(f.fps.iloc[-1]), fps_mean=round(float(f.fps.mean()), 1), power_mean=round(float(busy.vdd_in_w.mean()), 2),
             power_first_sixth=round(float(first.vdd_in_w.mean()), 2), power_last_sixth=round(float(last.vdd_in_w.mean()), 2), tj_first_sixth=round(float(first.tj_c.mean()), 1), tj_last_sixth=round(float(last.tj_c.mean()), 1), tj_max=float(busy.tj_c.max()), samples=len(busy))
    J['energy_mj'] = round(1000 * J['power_mean'] / J['fps_mean'], 1); json.dump(J, open(f'{O}/power_modes/long_run.json', 'w'), indent=1); print(t[t.prec == 'fp16'].pivot(index='model', columns='mode', values=['continuous_ms', 'power_w', 'energy_mj']).loc[ORDER].to_string()); print(J)
    if os.path.exists(f'{S}/power_modes/monitor_day.txt'):
        log = [l for l in open(f'{S}/power_modes/log.txt') if 'measuring mode' in l or 'long run' in l or 'failures' in l]; assert [l.split()[-1] for l in log[:3]] == ['15W', '25W', 'MAXN_SUPER'] and 'long run' in log[3] and '(0 failures)' in log[4]; cut = [l[:19] for l in log]
        day = monitor(f'{S}/power_modes/monitor_day.txt'); day['part'] = [next((n for n, a, b in zip(('15W', '25W', 'MAXN_SUPER', '30-minute run'), cut, cut[1:]) if a <= x < b), 'before' if x < cut[0] else 'after') for x in day.time]
        day.to_csv(f'{O}/power_modes/clocks.csv', index=False); hour = monitor(f'{S}/power_modes/monitor_history.txt'); hour = hour[hour.time < cut[0]]; hour.to_csv(f'{O}/power_modes/clocks_by_hour.csv', index=False)
        print('fixed clocks by hour until the session:', hour.time.iloc[0], hour.time.iloc[-1], len(hour), {c: sorted(hour[c].unique()) for c in ('gpu_mhz', 'cpu_min_mhz', 'memory_mhz')}); print(day[day.gpu_pct > 50].groupby('part').gpu_mhz.value_counts().to_string())

if os.path.isdir(f'{S}/prototype'):
    os.makedirs(f'{O}/prototype', exist_ok=True); stages, agree, sizes = [], [], []; large = set(open(f'{S}/prototype/large_test_images.txt').read().split('\n')) - {''}; assert len(large) == 9
    for d in sorted(glob.glob(f'{S}/prototype/client/*/summary.json')):
        run = os.path.basename(os.path.dirname(d)); j = json.load(open(d)); r = pd.read_csv(f'{os.path.dirname(d)}/requests.csv'); r.dropna(axis=1, how='all').to_csv(f'{O}/prototype/requests_{run}.csv', index=False)
        for path in ('triton', 'app'):
            if path not in j: continue
            stages += [dict(run=run, backend=run.split('_')[0], path=path, stage=k, **v) for k, v in j[path]['stages_ms'].items()]; q = r[r.path.str.startswith(path)]; assert len(q) == j[path]['requests'] == 325 * j['reps'] and q.groupby('file').pred.nunique().max() == 1, (run, path)
            for k, g in q.groupby(q.file.isin(large)): sizes.append(dict(run=run, backend=run.split('_')[0], path=path, image='2560x1920' if k else '1024x768', images=g.file.nunique(), mean_total_ms=round(g.total_ms.mean(), 3), median_total_ms=round(g.total_ms.median(), 3)))
            one = q[q.rep == 0]; agree.append(dict(run=run, backend=run.split('_')[0], path=path, requests=len(q), images=len(one), correct=int((one.pred == one.true).sum()), equal_to_pytorch=int((one.pred == one.pytorch_pred).sum()), different=';'.join(one.file[one.pred != one.pytorch_pred])))
    pd.DataFrame(stages).to_csv(f'{O}/prototype/stages.csv', index=False); pd.DataFrame(agree).to_csv(f'{O}/prototype/agreement.csv', index=False); pd.DataFrame(sizes).to_csv(f'{O}/prototype/by_image_size.csv', index=False); print(pd.DataFrame(sizes).to_string(index=False)); print(pd.DataFrame(stages).to_string(index=False)); print(pd.DataFrame(agree).to_string(index=False))
