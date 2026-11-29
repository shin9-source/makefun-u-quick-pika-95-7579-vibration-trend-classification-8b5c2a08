"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR. Python 3.13 stdlib only, deterministic, no network.
"""
import json
import math
import os
import statistics

LOG3 = math.log10(3.0)
T_CONFIRM = math.log10(1.17)   # smoothed departure that counts as a change
T_ONSET_S = math.log10(1.15)   # smoothed level that marks "clearly elevated"
T_BASE_RAW = math.log10(1.12)  # raw reading still "at baseline"
T_SPIKE_PEAK = math.log10(1.30)  # peak must exceed the end level by this
T_SPIKE_END = math.log10(1.40)   # end level must be within this of baseline
T_RISE_END = math.log10(1.07)  # last-quarter vs prior-quarter gap for a rise
T_TAIL = math.log10(1.20)      # tail readings clearly elevated (rule C)
T_TAIL_COUNT = math.log10(1.15)
T_ELEV = math.log10(1.15)      # elevated run (spike duration check)


def med(xs):
    return statistics.median(xs)


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    lv_all = [math.log10(v) if v > 0 else None for v in vs]

    # ---- floor / active split: largest gap in sorted log-values ----
    # Primary: a >=3x gap. Fallback: a >=1.5x gap, only for a tight low
    # cluster (an interleaved floor whose values bridge the gap).
    # Gates stop a big step's pre-level being mistaken for a floor: the
    # low cluster must sit >=3x below the HIGH cluster's median, and
    # either its time range must overlap the active readings' range
    # (interleaved floor) or it must sit >=15x below the high median
    # (a lone block). The reference is the high cluster, never the
    # global median: when floor readings are >= half the case, the
    # global median itself is a floor value and the gates would reject
    # a genuine floor block (e.g. floor 0-60d, active 60-90d).
    pos = sorted(x for x in lv_all if x is not None)
    is_low = [False] * n
    if len(pos) >= 4:
        bg, bi = 0.0, -1
        for i in range(len(pos) - 1):
            g = pos[i + 1] - pos[i]
            if g > bg:
                bg, bi = g, i
        need = max(2.0, 0.05 * n)
        for gmin in (LOG3, math.log10(1.5)):
            if bg < gmin:
                continue
            nlo, nhi = bi + 1, len(pos) - bi - 1
            if nlo < need or nhi < need:
                break
            lo, hi = pos[:bi + 1], pos[bi + 1:]
            if med(hi) - med(lo) < LOG3:
                break
            thr = (pos[bi] + pos[bi + 1]) / 2.0
            tlo = [ts[k] for k in range(n)
                   if lv_all[k] is not None and lv_all[k] < thr]
            thi = [ts[k] for k in range(n)
                   if lv_all[k] is not None and lv_all[k] >= thr]
            overlap = (thi and tlo and min(thi) < max(tlo)
                       and max(thi) > min(tlo))
            if gmin < LOG3:
                if len(lo) < 4:
                    break
                q = statistics.quantiles(lo, n=4)
                if q[2] - q[0] > 0.25:
                    break
            if not overlap and med(lo) > med(hi) - math.log10(15.0):
                break
            is_low = [(x is None or x < thr) for x in lv_all]
            break

    # ---- runs of low readings: >=3 inactive, 1-2 glitch ----
    inactive = [False] * n
    glitch = [False] * n
    i = 0
    while i < n:
        if is_low[i]:
            j = i
            while j < n and is_low[j]:
                j += 1
            for k in range(i, j):
                if j - i >= 3:
                    inactive[k] = True
                else:
                    glitch[k] = True
            i = j
        else:
            i += 1

    # ---- rule A / B on the active set (glitch timestamps count) ----
    act_t = [ts[k] for k in range(n) if not inactive[k]]
    if len(act_t) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None

    # ---- level readings: active, non-glitch, with a value ----
    lev_t, lev_v = [], []
    for k in range(n):
        if not inactive[k] and not glitch[k] and lv_all[k] is not None:
            lev_t.append(ts[k])
            lev_v.append(lv_all[k])
    m = len(lev_t)
    if m < 10:
        return "insufficient_data", None

    # ---- robust smoothed log-level: median of <=7 readings, <=10 days ----
    s = []
    for i in range(m):
        lo, hi = i, i
        while lo > 0 and i - lo < 3 and lev_t[i] - lev_t[lo - 1] <= 10.0:
            lo -= 1
        while hi < m - 1 and hi - i < 3 and lev_t[hi + 1] - lev_t[i] <= 10.0:
            hi += 1
        s.append(med(lev_v[lo:hi + 1]))

    # ---- early baseline: median of the first raw level readings ----
    # Raw values (not smoothed) so a brief early burst cannot inflate the
    # baseline through the smoothing window's shadow. Values far below
    # the early upper level are floor contamination, not baseline.
    k0 = max(10, min(25, m // 3))
    early = lev_v[:k0]
    p75 = statistics.quantiles(early, n=4)[2]
    keep = [x for x in early if x >= p75 - LOG3]
    pre = med(keep) if keep else med(early)

    # ---- scan for the dominant sustained departure ----
    # A departure must clear the bar on a 7-reading window and persist
    # on a 14-reading window (kills brief bursts / cycle bumps). Among
    # the runs that do, take the one with the largest departure.
    d7 = []
    d14 = []
    for i in range(m):
        w = s[i:min(m, i + 7)]
        d7.append(med(w) - pre if len(w) >= 3 else -1e9)
        w2 = s[i:min(m, i + 14)]
        d14.append(med(w2) - pre if len(w2) >= 5 else -1e9)
    runs = []
    i = 0
    while i < m:
        if d7[i] >= T_CONFIRM and d14[i] >= math.log10(1.12):
            j = i
            while j < m and d7[j] >= T_CONFIRM \
                    and d14[j] >= math.log10(1.12):
                j += 1
            runs.append([i, j - 1])
            i = j
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 3:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    istar = None
    if merged:
        best = max(merged, key=lambda r: max(d7[r[0]:r[1] + 1]))
        istar = best[0]

    if istar is not None:
        onset = refine_onset(istar, s, lev_t, lev_v, pre)
        shape = shape_of(istar, onset, s, lev_t, pre)
        if shape == "transient":
            return ("insufficient_data", None) if tail_c(lev_t, lev_v, act_t, pre) \
                else ("no_change", None)
        if confirmed(onset, act_t):
            return shape, onset
        return "insufficient_data", None

    if tail_c(lev_t, lev_v, act_t, pre):
        return "insufficient_data", None
    return "no_change", None


def refine_onset(istar, s, lev_t, lev_v, pre):
    """Onset = midpoint between the last pre-departure reading and the
    first reading of the departure. The departure is where the smoothed
    level starts climbing steeply (a flat bump at the baseline's upper
    edge is not the departure); fall back to the first sustained level
    crossing when no steep climb is found."""
    m = len(lev_t)
    h = pre + T_ONSET_S
    # 5-day forward slope of the smoothed log-level, per day (two-pointer)
    slope = [0.0] * m
    j = 0
    for i in range(m):
        if j < i:
            j = i
        while j < m - 1 and lev_t[j + 1] - lev_t[i] < 5.0:
            j += 1
        span = lev_t[j] - lev_t[i]
        if span >= 1.0:
            slope[i] = (s[j] - s[i]) / span
    lo = max(0, istar - 20)
    hi = min(m, istar + 15)
    js = None
    for j in range(lo, hi):
        if slope[j] >= 0.01 and s[j] > pre + math.log10(1.08):
            js = j
            break
    if js is not None:
        jf = js
        while jf < m and s[jf] <= h:
            jf += 1
        if jf >= m:
            jf = js
        if jf > 0:
            return (lev_t[jf - 1] + lev_t[jf]) / 2.0
        return lev_t[jf]
    # fallback: first sustained level crossing, then the last baseline pair
    je = istar
    h10 = pre + math.log10(1.10)
    for j in range(lo, hi):
        if s[j] > h:
            end = min(m, j + 10)
            if end - j >= 5 and all(s[k] > h10 for k in range(j, end)):
                je = j
                break
    k = None
    for kk in range(min(je, m - 1), max(-1, je - 20), -1):
        if lev_v[kk] <= pre + T_BASE_RAW and \
                (kk == 0 or lev_v[kk - 1] <= pre + T_BASE_RAW):
            k = kk
            break
    if k is None:
        return lev_t[je]
    if k + 1 < m:
        return (lev_t[k] + lev_t[k + 1]) / 2.0
    return lev_t[k]


def confirmed(onset, act_t):
    pre_t = [t for t in act_t if t < onset]
    post_t = [t for t in act_t if t >= onset]
    if len(pre_t) < 6 or len(post_t) < 7:
        return False
    if pre_t[-1] - pre_t[0] < 10.0:
        return False
    # Post span is measured from the last pre-departure reading, not
    # from the refined midpoint onset: the true departure starts
    # somewhere in [last pre, first elevated], so the midpoint estimate
    # can sit up to a sampling gap late and must not disqualify a
    # confirmable change (e.g. a slow rise with only ~15d of post data
    # whose refined onset lands 0.5d late, leaving 13.97d < 14d).
    if post_t[-1] - pre_t[-1] < 14.0:
        return False
    return True


def shape_of(istar, onset, s, lev_t, pre):
    """spike_recovery / step_stable / sustained_rise / transient."""
    m = len(lev_t)
    jon = 0
    while jon < m and lev_t[jon] < onset:
        jon += 1
    base = jon if jon < m else istar
    post = s[base:]
    if len(post) < 3:
        base = istar
        post = s[base:]
    q = max(3, len(post) // 4)
    end_idx = len(post) - q
    # extend the tail back until it spans >= 7 days: a dense cluster of
    # readings on the last day must not dominate the end level
    last_t = lev_t[base + len(post) - 1]
    while end_idx > 0 and last_t - lev_t[base + end_idx] < 7.0:
        end_idx -= 1
    end_level = med(post[end_idx:])
    peak = max(post)
    if peak - end_level >= T_SPIKE_PEAK and end_level - pre < T_SPIKE_END:
        # genuine spike needs a multi-reading, multi-day elevated run;
        # centre the run on the first elevated reading at/after istar
        # (istar itself can sit just before the elevation)
        thr_e = pre + T_ELEV
        c = istar
        while c < m and s[c] <= thr_e:
            c += 1
        if c >= m:
            return "transient"
        a = c
        while a > 0 and s[a - 1] > thr_e:
            a -= 1
        b = c
        while b < m - 1 and s[b + 1] > thr_e:
            b += 1
        if b - a + 1 >= 3 and lev_t[b] - lev_t[a] >= 4.0:
            return "spike_recovery"
        return "transient"
    if end_level - pre < T_CONFIRM:
        return "transient"
    # rise = still climbing at the end; step = flat tail. A ramp-step
    # climbs early then plateaus, so compare the last two quarters.
    L = len(post)
    if L >= 12:
        q3 = med(post[2 * L // 4:3 * L // 4])
        q4 = med(post[3 * L // 4:])
    elif L >= 4:
        q3 = med(post[:L // 2])
        q4 = med(post[L // 2:])
    else:
        return "step_stable"
    if q4 - q3 >= T_RISE_END:
        return "sustained_rise"
    return "step_stable"


def tail_c(lev_t, lev_v, act_t, pre):
    """Rule C: a clear upward departure only at the very end, 2-5 elevated
    active readings, last active time < 7 days past the departure start."""
    m = len(lev_t)
    e = 0
    j = m - 1
    while j >= 0 and lev_v[j] > pre + T_TAIL_COUNT:
        e += 1
        j -= 1
    if e < 2 or e > 5:
        return False
    first = j + 1
    before = lev_v[max(0, first - 10):first]
    if before and med(before) > pre + math.log10(1.05):
        return False
    if med(lev_v[first:]) <= pre + T_TAIL:
        return False
    t_first = lev_t[first]
    t_prev = None
    for t in act_t:
        if t < t_first:
            t_prev = t
        else:
            break
    if t_prev is None:
        return False
    return act_t[-1] - (t_prev + t_first) / 2.0 < 7.0


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            import traceback
            traceback.print_exc()
            label, onset = "insufficient_data", None
        text = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":")) + "\n"
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
