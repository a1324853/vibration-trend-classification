"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the
matching .out file in MAKEFUN_OUTPUT_DIR.

Method (log space throughout, since amplitudes and their changes are
multiplicative):
  1. Split off low "floor" readings (inactive periods) at the largest gap
     in the sorted log values, when the low group behaves like a floor:
     interleaved with active readings, a block flanked by active readings,
     a block at the end, or a ragged low block at the start.
  2. Apply the brief's sufficiency rules on the active readings.
  3. Clean isolated glitches with a median filter, bin by time, and look
     for a spike (a high window that returns to baseline), a single
     changepoint (step vs sustained rise by transition width and whether
     the level is still rising at the end), or a pure slope (slow rise).
  4. Confirm a change against the brief's gates (pre/post counts and
     spans); a clear departure that cannot be confirmed is
     insufficient_data, as is a short elevated tail (rule C).
"""

import json
import math
import os
from bisect import bisect_left

LN_GAP_FLOOR = 0.36   # smallest log gap that can separate floor from active
LN_FLOOR_MIN = 0.55   # smallest median separation for a floor split


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = min(len(sorted_xs) - 1, max(0, int(q * len(sorted_xs))))
    return sorted_xs[i]


# ---------------------------------------------------------------- floor

def _is_floor(ts, y, low_idx, high_idx):
    """Decide whether the low group separated by the largest log gap is a
    floor (inactive readings) rather than a genuine low plateau."""
    low_set = set(low_idx)
    order = sorted(range(len(ts)), key=lambda i: ts[i])
    flags = [i in low_set for i in order]
    transitions = sum(1 for a, b in zip(flags, flags[1:]) if a != b)
    t_low = [ts[i] for i in low_idx]
    t_high = [ts[i] for i in high_idx]
    if transitions == 0:
        return False
    if transitions >= 2:
        # A low block flanked by active readings, low blocks at both ends,
        # or floor readings interleaved with active ones.
        return True
    # Single transition: one group, then the other.
    if not flags[0]:
        # High group first, low group at the very end: the sensor went
        # inactive (there is no "drop" label); treat the tail as floor.
        return True
    # Low group first, then active: a floor only if the low group is
    # ragged / multi-level, far below, or the active part is short.
    ys_low = sorted(y[i] for i in low_idx)
    internal_gap = max(
        (b - a for a, b in zip(ys_low, ys_low[1:])), default=0.0)
    med_low = median(ys_low)
    med_high = median([y[i] for i in high_idx])
    span_high = max(t_high) - min(t_high)
    if internal_gap >= 0.35:
        return True
    if ys_low[-1] - ys_low[0] >= 0.8:
        return True
    if med_high - med_low >= 1.6:
        return True
    if span_high < 20.0 and med_high - med_low >= 1.0:
        return True
    return False


def floor_filter(ts, y):
    """Return indices of the active readings (floor readings removed)."""
    idx = list(range(len(ts)))
    for _ in range(3):
        if len(idx) < 20:
            break
        order = sorted(idx, key=lambda i: y[i])
        ys = [y[i] for i in order]
        best_gap, best_p = 0.0, -1
        for p in range(len(ys) - 1):
            g = ys[p + 1] - ys[p]
            if g > best_gap:
                best_gap, best_p = g, p
        if best_p < 0 or best_gap < LN_GAP_FLOOR:
            break
        low_idx = order[:best_p + 1]
        high_idx = order[best_p + 1:]
        if len(low_idx) < 2 or len(high_idx) < 8:
            break
        if len(low_idx) > 0.65 * len(idx):
            break
        med_low = median([y[i] for i in low_idx])
        med_high = median([y[i] for i in high_idx])
        if med_high - med_low < LN_FLOOR_MIN:
            break
        if not _is_floor(ts, y, low_idx, high_idx):
            break
        idx = high_idx
    return sorted(idx, key=lambda i: ts[i])


# ---------------------------------------------------------------- helpers

def median_filter(y, k=5):
    n = len(y)
    h = k // 2
    out = []
    for i in range(n):
        out.append(median(y[max(0, i - h):i + h + 1]))
    return out


def is_glitch(y, i):
    """An isolated high reading whose neighbours sit far below it."""
    n = len(y)
    if n < 3:
        return False
    if 0 < i < n - 1:
        return y[i] - max(y[i - 1], y[i + 1]) >= 0.5
    if i == 0:
        return y[0] - y[1] >= 0.6 and (n < 3 or y[0] - y[2] >= 0.5)
    return y[-1] - y[-2] >= 0.6 and y[-1] - y[-3] >= 0.5


def make_bins(ts, y, weights_n):
    """Aggregate the cleaned series into time bins (median per bin)."""
    n = len(ts)
    span = ts[-1] - ts[0]
    nbins = int(min(140, max(24, n // 2)))
    width = span / nbins if span > 0 else 1.0
    if width <= 0:
        width = 1.0
    bins = {}
    for t, v in zip(ts, y):
        b = int((t - ts[0]) / width)
        bins.setdefault(b, []).append(v)
    bt, bv, bw = [], [], []
    for b in sorted(bins):
        vals = bins[b]
        bt.append(ts[0] + (b + 0.5) * width)
        bv.append(median(vals))
        bw.append(min(len(vals), 25))
    return bt, bv, bw


def best_split(bv, bw, min_seg=3):
    """Best single changepoint of the binned series by weighted SSE."""
    n = len(bv)
    if n < 2 * min_seg:
        return None
    s0 = [0.0]
    s1 = [0.0]
    s2 = [0.0]
    for v, w in zip(bv, bw):
        s0.append(s0[-1] + w)
        s1.append(s1[-1] + w * v)
        s2.append(s2[-1] + w * v * v)

    def cost(a, b):
        w = s0[b] - s0[a]
        if w <= 0:
            return 0.0
        m = (s1[b] - s1[a]) / w
        return (s2[b] - s2[a]) - w * m * m

    total = cost(0, n)
    best = None
    for s in range(min_seg, n - min_seg + 1):
        c = cost(0, s) + cost(s, n)
        if best is None or c < best[1]:
            best = (s, c)
    if best is None:
        return None
    s = best[0]
    lev_a = (s1[s] - s1[0]) / (s0[s] - s0[0])
    lev_b = (s1[n] - s1[s]) / (s0[n] - s0[s])
    return s, lev_a, lev_b, total - best[1]


def wls_slope(bt, bv, bw, a=0, b=None):
    """Weighted least-squares slope over bins [a, b)."""
    if b is None:
        b = len(bt)
    sw = sum(bw[a:b])
    if sw <= 0 or b - a < 2:
        return 0.0
    mt = sum(w * t for t, w in zip(bt[a:b], bw[a:b])) / sw
    mv = sum(w * v for v, w in zip(bv[a:b], bw[a:b])) / sw
    num = sum(w * (t - mt) * (v - mv)
              for t, v, w in zip(bt[a:b], bv[a:b], bw[a:b]))
    den = sum(w * (t - mt) ** 2 for t, w in zip(bt[a:b], bw[a:b]))
    return num / den if den > 0 else 0.0


def level_between(bt, bv, t0, t1):
    vals = [v for t, v in zip(bt, bv) if t0 <= t <= t1]
    return median(vals) if vals else None


def fit_flat_ramp(bt, bv, bw):
    """Fit 'flat at A until tau, then a linear ramp in log space' over the
    bins and return the best tau. A threshold crossing dates a slow rise
    late; the fitted kink dates its start."""
    n = len(bt)
    best = None
    for ti in range(2, n - 2):
        tau = bt[ti]
        sw = sum(bw[:ti])
        if sw <= 0:
            continue
        a_lev = sum(w * v for v, w in zip(bv[:ti], bw[:ti])) / sw
        num = 0.0
        den = 0.0
        for t, v, w in zip(bt[ti:], bv[ti:], bw[ti:]):
            x = t - tau
            num += w * x * (v - a_lev)
            den += w * x * x
        if den <= 0:
            continue
        m = max(0.0, num / den)
        sse = 0.0
        for t, v, w in zip(bt, bv, bw):
            pred = a_lev if t <= tau else a_lev + m * (t - tau)
            sse += w * (v - pred) ** 2
        if best is None or sse < best[1]:
            best = (tau, sse)
    return best[0] if best else None


# ---------------------------------------------------------------- classify

def classify(ts, vs):
    n = len(ts)
    y = [math.log(v) for v in vs]

    act = floor_filter(ts, y)
    ta = [ts[i] for i in act]
    ya = [y[i] for i in act]

    # Rules A and B take precedence regardless of shape.
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # Robust point noise from successive differences of the active series.
    diffs = [abs(b - a) for a, b in zip(ya, ya[1:])]
    sigma = 1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.1
    sigma = min(max(sigma, 0.02), 0.6)

    yc = median_filter(ya, 5)
    bt, bv, bw = make_bins(ta, yc, None)
    nb = len(bt)
    span = ta[-1] - ta[0]
    med_bin_n = median(bw) if bw else 1
    sigma_bin = sigma / math.sqrt(max(1.0, med_bin_n))
    thresh = max(0.15, 2.2 * sigma_bin)

    base_first = median(bv[:max(3, nb // 5)])
    base_all = median(bv)

    def onset_midpoint(k):
        """Midpoint between active readings k-1 and k (generator style)."""
        if k <= 0:
            return ta[0]
        if k >= len(ta):
            return ta[-1]
        return 0.5 * (ta[k - 1] + ta[k])

    def first_cross_index(level, start=0):
        """First active index where the cleaned series crosses level and
        stays above it (at least 5 of the next 6 readings), so a brief
        transient of a few readings does not count as a departure."""
        for i in range(start, len(ta)):
            if yc[i] > level:
                window = yc[i:i + 6]
                above = sum(1 for v in window if v > level)
                if above < min(5, len(window)):
                    continue
                # Persistence: a median filter spreads a 3-reading
                # transient over ~6 readings, so also require the
                # following readings to stay above the level.
                nxt = yc[i + 4:i + 10]
                if len(nxt) >= 4:
                    above2 = sum(1 for v in nxt if v > level)
                    if above2 < (2 * len(nxt)) // 3:
                        continue
                return i
        return None

    def gates_ok(oi, spike=False):
        pre_t = ta[:oi]
        post_t = ta[oi:]
        if len(pre_t) < 6 or (pre_t and pre_t[-1] - pre_t[0] < 10.0):
            return False
        if len(post_t) < 7 or (post_t and post_t[-1] - post_t[0] < 14.0):
            return False
        return True

    def tail_departure():
        """A clear upward departure confined to the very end (rule C and
        the ambiguous zone next to it). Returns True if one is present."""
        # Departure scan against the level of the first 60% of the span.
        cut = ta[0] + 0.6 * span
        pre = [v for t, v in zip(ta, ya) if t <= cut]
        if len(pre) < 8:
            return False
        base = median(pre)
        level = base + max(0.30, thresh + 0.08)
        k = first_cross_index(level)
        if k is None:
            return False
        # The departure must be the only one: everything before k sits at
        # baseline (cleaned), and it must start in the last part.
        if ta[k] < ta[0] + 0.55 * span:
            return False
        elev = [i for i in range(k, len(ta))
                if ya[i] > level and not is_glitch(ya, i)]
        if len(elev) < 2:
            return False
        return True

    # ---- spike scan on bins -------------------------------------------
    def scan_spike(bt_, bv_):
        nb_ = len(bt_)
        best = None
        if nb_ < 9:
            return None
        binw = bt_[1] - bt_[0] if nb_ > 1 else 1.0
        for i in range(2, nb_ - 2):
            pre_vals = bv_[max(0, i - 40):i]
            if len(pre_vals) < 3:
                continue
            pre_lev = median(pre_vals)
            if bv_[i] < pre_lev + 0.18:
                continue
            for j in range(i, nb_ - 2):
                if bt_[j] - bt_[i] > 14.0 or j - i > 24:
                    break
                win = median(bv_[i:j + 1])
                post_vals = bv_[j + 1:j + 41]
                if len(post_vals) < 3:
                    continue
                post_lev = median(post_vals)
                elev = win - pre_lev
                if (elev >= max(0.32, thresh + 0.10)
                        and post_lev - pre_lev <= 0.22
                        and win - post_lev >= 0.28):
                    # Restart transient? Window starts right after a long
                    # active-time gap: skip it.
                    k0 = bisect_left(ta, bt_[i] - 0.5 * binw)
                    gap_before = (ta[k0] - ta[k0 - 1]) if 0 < k0 < len(ta) else 0.0
                    if gap_before >= 6.0:
                        continue
                    if best is None or elev > best[0]:
                        best = (elev, bt_[i], bt_[j], pre_lev)
        return best

    spike = scan_spike(bt, bv)
    if spike is None and span > 250.0:
        # Short spikes vanish in coarse bins of a long series: rescan
        # on finer bins.
        fb_t, fb_v, _ = make_bins(ta, yc, None)
        # make_bins targets ~n/2 bins; rebuild with an explicit width
        width = max(0.5, span / 500.0)
        bins = {}
        for t, v in zip(ta, yc):
            bins.setdefault(int((t - ta[0]) / width), []).append(v)
        fb_t = [ta[0] + (b + 0.5) * width for b in sorted(bins)]
        fb_v = [median(bins[b]) for b in sorted(bins)]
        spike = scan_spike(fb_t, fb_v)
    if spike is not None:
        elev, win_start, win_end, pre_lev = spike
        level = pre_lev + 0.5 * elev
        # Onset from the raw active readings around the window: the
        # cleaned series can stay under the half-height level when the
        # spike holds only a handful of readings.
        k = None
        start_idx = bisect_left(ta, win_start - 1.0)
        for idx in range(start_idx, len(ta)):
            if ta[idx] > win_end + 2.0:
                break
            if ya[idx] > level and sum(
                    1 for v in ya[idx:idx + 5] if v > level) >= 3:
                k = idx
                break
        if k is None:
            k = bisect_left(ta, win_start)
        if 0 < k < len(ta):
            if gates_ok(k, spike=True):
                return "spike_recovery", onset_midpoint(k)
            return "insufficient_data", None

    # ---- single changepoint: step or sustained rise --------------------
    split = best_split(bv, bw)
    if split is not None:
        s, lev_a, lev_b, gain = split
        if lev_b - lev_a >= thresh:
            # Recovery inside the post part? Then it is a spike the bin
            # scan missed (e.g. a long one).
            sub = best_split(bv[s:], bw[s:], min_seg=2)
            if sub is not None:
                s2, hi_lev, lo_lev, _ = sub
                if (hi_lev - lo_lev >= 0.30 and lo_lev - lev_a <= 0.22
                        and bt[s + s2] - bt[s] <= 40.0):
                    level = lev_a + 0.5 * (lev_b - lev_a)
                    k = first_cross_index(level)
                    if k is not None:
                        if gates_ok(k, spike=True):
                            return "spike_recovery", onset_midpoint(k)
                        return "insufficient_data", None
            delta = lev_b - lev_a
            # Departure start: first sustained crossing of a low threshold
            # over the early pre-split baseline (the split's own pre level
            # already averages in the early rise, so it starts too high).
            base_pre = median(bv[:max(3, s // 2)])
            dep_level = base_pre + max(0.09, 0.13 * delta)
            k = first_cross_index(dep_level)
            if k is None:
                k = bisect_left(ta, bt[s])
            # Transition width between 30% and 70% crossings (bins).
            lo_t = hi_t = None
            for t, v in zip(bt, bv):
                if v <= lev_a + 0.30 * delta:
                    lo_t = t
                if hi_t is None and v >= lev_a + 0.70 * delta:
                    hi_t = t
            width = (hi_t - lo_t) if (lo_t is not None and hi_t is not None) else span
            # Still rising at the end?
            tail_a = max(0, int(nb * 0.8))
            tail_rise = wls_slope(bt, bv, bw, tail_a) * (bt[-1] - bt[tail_a]) if nb - tail_a >= 2 else 0.0
            after_start = level_between(bt, bv, bt[s], bt[s] + 0.25 * (bt[-1] - bt[s]))
            after_end = level_between(bt, bv, bt[-1] - 0.25 * (bt[-1] - bt[s]), bt[-1])
            still_rising = tail_rise >= 0.18 or (
                after_start is not None and after_end is not None
                and after_end - after_start >= max(0.20, 0.35 * delta))
            if not still_rising and width <= max(10.0, 0.22 * span):
                label = "step_stable"
            elif not still_rising and width <= max(10.0, 0.35 * span) \
                    and tail_rise <= 0.10:
                label = "step_stable"
            else:
                label = "sustained_rise"
            if label == "step_stable":
                # A second comparable upward jump on either side of the
                # split makes it a two-stage rise, not a single step.
                for a0, a1 in ((0, s), (s, nb)):
                    if a1 - a0 >= 6:
                        sub2 = best_split(bv[a0:a1], bw[a0:a1], min_seg=3)
                        if sub2 is not None and sub2[2] - sub2[1] >= max(
                                0.18, 0.35 * delta):
                            label = "sustained_rise"
                            break
            if label == "sustained_rise":
                # Blend: the flat+ramp kink dates a slow rise well, but
                # on a noisy or blocky series it can sit far from the
                # threshold crossing; trust it only when the two roughly
                # agree, else keep the crossing.
                cross_onset = onset_midpoint(k)
                tau = fit_flat_ramp(bt, bv, bw)
                if (tau is not None and ta[0] < tau < ta[-1]
                        and abs(tau - cross_onset) <= max(5.0, 0.08 * span)):
                    kk = bisect_left(ta, tau)
                    if gates_ok(kk):
                        return label, tau
                if gates_ok(k):
                    return label, cross_onset
                return "insufficient_data", None
            if gates_ok(k):
                return label, onset_midpoint(k)
            return "insufficient_data", None

    # ---- pure slope: slow sustained rise -------------------------------
    slope = wls_slope(bt, bv, bw)
    start_lev = median(bv[:max(3, nb // 6)])
    end_lev = median(bv[-max(3, nb // 6):])
    if slope * span >= max(0.34, thresh + 0.12) and end_lev - start_lev >= 0.30:
        dep_level = start_lev + max(0.10, 0.15 * (end_lev - start_lev))
        k = first_cross_index(dep_level)
        if k is not None:
            cross_onset = onset_midpoint(k)
            tau = fit_flat_ramp(bt, bv, bw)
            if (tau is not None and ta[0] < tau < ta[-1]
                    and abs(tau - cross_onset) <= max(5.0, 0.08 * span)):
                kk = bisect_left(ta, tau)
                if gates_ok(kk):
                    return "sustained_rise", tau
            if gates_ok(k):
                return "sustained_rise", cross_onset
            return "insufficient_data", None

    # ---- tail departure / nothing --------------------------------------
    if tail_departure():
        return "insufficient_data", None
    return "no_change", None


def solve_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        result = solve_file(os.path.join(in_dir, name))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
