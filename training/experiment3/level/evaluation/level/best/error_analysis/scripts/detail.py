"""Per-token detail for chosen scans: GT, base / no_skip predictions, raw heads, key landmarks."""
import glob, os, sys
import numpy as np
sys.path.insert(0, '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level')
import training as tr
OUT = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment3/level/evaluation/level/best/error_analysis/model_out'
NAME = lambda v: tr.VERSE_NAME.get(int(v), '?') if v else '-'
LM = tr.LM
which, mode = sys.argv[1], sys.argv[2]
for s in sys.argv[3:]:
    d = dict(np.load(f'{OUT}/{which}__{mode}/{s}.npz', allow_pickle=True))
    lm = d['v0_lm']; lev = d['v0_level']; jun = d['v0_junction']; reg = d['v0_region']
    print(f'===== {s} ({d["anatomy"]})')
    print('   gt    base  noskip | head  p    junction     | rib L/R mm  gap L/R mm bear above below | sacr_v skull_v hip_mm stern_mm | h mm  ml   src')
    for j in range(len(d['v0_ids'])):
        o = lm[j]
        pl = np.exp(lev[j] - lev[j].max()); pl /= pl.sum()
        b = NAME(tr.STATES[d['v0_base_states'][j]][1]); n = NAME(tr.STATES[d['v0_no_skip_states'][j]][1])
        g = NAME(d['v0_labels'][j])
        flag = ' ' if g in ('-', b) else 'X'
        print(f' {flag} {g:<5} {b:<5} {n:<6} | {tr.LEVELS[lev[j].argmax()]:<5} {pl.max():.2f} {tr.JUNCTIONS[jun[j].argmax()]:<14}| '
              f'{o[LM["rib_len_left"]]*100:4.0f} {o[LM["rib_len_right"]]*100:4.0f}  {o[LM["rib_gap_left"]]*20:4.0f} {o[LM["rib_gap_right"]]*20:4.0f}   {o[LM["rib_bearing"]]:.0f}   {o[LM["ribbed_above"]]*12:4.0f}  {o[LM["ribbed_below"]]*12:4.0f}  | '
              f'{o[LM["sacrum_vert"]]*25 if o[LM["sacrum_seen"]] else float("nan"):5.1f} {o[LM["skull_vert"]]*25 if o[LM["skull_seen"]] else float("nan"):6.1f} {o[LM["hip_mm"]]*300 if o[LM["hip_seen"]] else float("nan"):6.0f} {o[LM["sternum_mm"]]*300 if o[LM["sternum_seen"]] else float("nan"):6.0f}  | '
              f'{o[LM["height"]]*50:4.0f} {o[LM["whole_ml"]]*50:4.0f}  {"TS:"+NAME(d["ts_label"][j]) if d["source"][j] else "parts"}'
              + (f' cut {o[LM["cut_top"]]:.2f}/{o[LM["cut_bottom"]]:.2f}' if o[LM["cut_top"]] > 0 or o[LM["cut_bottom"]] > 0 else ''))
