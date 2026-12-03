import json, math, os, sys
from bisect import bisect_left

def med(a):
    s = sorted(a); n = len(s)
    return s[n//2] if n % 2 else (s[n//2-1] + s[n//2]) / 2

def solve(t, v):
    n = len(t)
    if n == 0:
        return {"label": "insufficient_data", "onset_time": None}
    # --- floor split: largest log-gap in the lower half of sorted values ---
    sv = sorted(v); logs = [math.log(x) for x in sv]
    overall_med = sv[n//2]
    thr = None; best_gap, best_k = 0.0, None
    for k in range(0, n-2):
        if sv[k] >= overall_med: break
        gap = logs[k+1] - logs[k]
        if gap > best_gap: best_gap, best_k = gap, k
    if best_k is not None:
        ratio = med(sv[best_k+1:]) / max(med(sv[:best_k+1]), 1e-12)
        ok = (best_gap > math.log(1.45) and ratio >= 2.9) or \
             (best_k == 0 and best_gap > math.log(4) and ratio >= 4) or \
             (best_k == 1 and best_gap > math.log(2.5) and ratio >= 3)
        if ok:
            thr = math.sqrt(sv[best_k] * sv[best_k+1])
    act = [(tt, x) for tt, x in zip(t, v) if thr is None or x > thr]
    na = len(act)
    # --- rules A and B on active readings (glitches included) ---
    if na < 15:
        return {"label": "insufficient_data", "onset_time": None}
    if act[-1][0] - act[0][0] < 14:
        return {"label": "insufficient_data", "onset_time": None}
    # --- glitch flags: isolated points far above the local median ---
    av = [x for _, x in act]
    glitch = [False]*na
    for i in range(na):
        w = [av[j] for j in range(max(0, i-3), min(na, i+4)) if j != i]
        if med(w) > 0 and av[i] > 3.0*med(w):
            glitch[i] = True
    S = [(tt, x) for (tt, x), g in zip(act, glitch) if not g]
    ns = len(S); st = [x[0] for x in S]; sx = [x[1] for x in S]
    if ns < 15:
        return {"label": "no_change", "onset_time": None}
    lx = [math.log(x) for x in sx]
    def seg_err(a):
        m = med(a); return sum(abs(x-m) for x in a)
    def hinge_err(ts, a, c0):
        t0 = ts[0]; den = sum((x-t0)**2 for x in ts)
        if den == 0: return seg_err(a)
        b = max(0.0, sum((x-t0)*(y-c0) for x, y in zip(ts, a)) / den)
        return sum(abs(y - (c0 + b*(x-t0))) for x, y in zip(ts, a))
    # --- split scan (on a reduced series when the series is long) ---
    if ns > 600:
        stride = (ns + 599) // 600
        R = S[::stride]
    else:
        R = S
    rt = [x[0] for x in R]; rx = [x[1] for x in R]
    rlx = [math.log(x) for x in rx]
    nr = len(R)
    null_err_r = seg_err(rlx)
    stats = {}
    best = None
    for k in range(5, nr-3):
        pre, post = rlx[:k], rlx[k:]
        e_c = seg_err(pre) + seg_err(post)
        e_h = seg_err(pre) + hinge_err(rt[k:], post, med(pre))
        e = min(e_c, e_h)
        stats[k] = e
        if best is None or e < best[0]: best = (e, k)
    split_err, kr = best
    null_err = seg_err(lx)
    improved = split_err < 0.82 * null_err_r
    k = bisect_left(st, rt[kr])
    pre_t, post_t = st[:k], st[k:]
    pre_x, post_x = sx[:k], sx[k:]
    pre_med, post_med = med(pre_x), med(post_x)
    up = post_med > pre_med
    shift = post_med / pre_med if up else 1.0
    sep = (sum(1 for x in post_x if x > pre_med) / max(1, len(post_x)) >= 0.65 and
           sum(1 for x in pre_x if x < post_med) / max(1, len(pre_x)) >= 0.65)
    def confirmed(p_t, p_x, q_t, q_x):
        return (len(p_x) >= 6 and (p_t[-1]-p_t[0]) >= 10 and
                len(q_x) >= 7 and (q_t[-1]-q_t[0]) >= 14)
    # --- rolling median (window 5) and spike detection ---
    rm = [med(sx[max(0, i-2):min(ns, i+3)]) for i in range(ns)]
    rm_sorted = sorted(rm)
    B = med(rm_sorted[:max(3, (2*ns)//5)])
    spike = None
    pk = max(range(ns), key=lambda i: rm[i])
    if rm[pk] >= B*1.4:
        lo = pk
        while lo > 0 and rm[lo-1] > B*1.15 and st[lo] - st[lo-1] <= 12: lo -= 1
        hi = pk
        while hi < ns-1 and rm[hi+1] > B*1.15 and st[hi+1] - st[hi] <= 12: hi += 1
        seg = sx[lo:hi+1]; after = sx[hi+1:]
        if (len(seg) >= 3 and len(after) >= 4 and st[hi] - st[lo] >= 2.0
                and lo >= 6 and st[lo-1] - st[0] >= 10
                and ns - lo >= 7 and st[-1] - st[lo] >= 14):
            tail_rm = rm[hi+5:]
            recurs = bool(tail_rm) and max(tail_rm) >= med(seg) * 0.9
            if med(after) < B + 0.45*(med(seg)-B) and not recurs:
                spike = (lo, hi+1)
    if spike is not None:
        i, j = spike
        later = improved and k >= j and post_med > B*1.4 and med(sx[-max(4, ns//6):]) > B*1.45
        if not later:
            onset = (st[i-1] + st[i]) / 2 if i > 0 else st[i]
            return {"label": "spike_recovery", "onset_time": onset}
    # --- persistent change gate, with neighbouring-split rescue ---
    def gate(p_t, p_x, q_t, q_x):
        pm, qm = med(p_x), med(q_x)
        if qm <= pm or qm / pm < 1.10: return False
        if not (sum(1 for x in q_x if x > pm) / len(q_x) >= 0.65 and
                sum(1 for x in p_x if x < qm) / len(p_x) >= 0.65): return False
        return confirmed(p_t, p_x, q_t, q_x) or qm / pm >= 1.6
    if not (improved and up and shift >= 1.10 and sep and gate(pre_t, pre_x, post_t, post_x)):
        fixed = False
        for k2r, e2 in sorted(stats.items(), key=lambda kv: kv[1]):
            if e2 >= 0.82 * null_err_r: break
            k2 = bisect_left(st, rt[k2r])
            if k2 == k or k2 < 5 or k2 > ns-3: continue
            p2_t, q2_t = st[:k2], st[k2:]
            p2_x, q2_x = sx[:k2], sx[k2:]
            if gate(p2_t, p2_x, q2_t, q2_x):
                k = k2; pre_t, post_t, pre_x, post_x = p2_t, q2_t, p2_x, q2_x
                pre_med, post_med = med(pre_x), med(post_x)
                shift = post_med / pre_med
                fixed = True
                break
        if not fixed:
            # rule C scan: short elevated tail on an otherwise judgeable series
            for m in range(2, 6):
                if ns - m < 13: break
                tail, rest = sx[-m:], sx[:-m]
                mid = (st[-m-1] + st[-m]) / 2
                if (med(tail) >= 1.4*med(rest) and st[-1] - mid < 7 and
                        med(sorted(rest)[-5:]) < 0.9*med(tail)):
                    return {"label": "insufficient_data", "onset_time": None}
            return {"label": "no_change", "onset_time": None}
    # rule C: the accepted change is only a short tail
    if len(post_x) <= 5:
        mid = (pre_t[-1] + post_t[0]) / 2
        if st[-1] - mid < 7:
            if max(pre_x) < post_med*0.9:
                return {"label": "insufficient_data", "onset_time": None}
            return {"label": "no_change", "onset_time": None}
    # --- onset: walk back to the last baseline reading, with re-baselining ---
    def walk_back(base_lvl, start):
        thr_on = base_lvl * 1.12
        suf = [float('inf')] * (ns + 1)
        for i2 in range(ns - 1, -1, -1): suf[i2] = min(rm[i2], suf[i2+1])
        for i2 in range(ns - 2, start, -1):
            if rm[i2] <= thr_on and suf[i2+1] > thr_on:
                return i2
        return None
    base0 = max(pre_med, med(pre_x[-12:]))
    oi = walk_back(base0, 0)
    base_used = base0
    for _ in range(3):
        if oi is None: break
        seg_rm = rm[oi+1:oi+9]
        if len(seg_rm) < 4: break
        h = len(seg_rm)//2
        if med(seg_rm[h:]) > med(seg_rm[:h]) * 1.1: break
        plat = med(seg_rm)
        if plat <= base0 * 1.12 * 1.12 and plat > base0:
            oi2 = walk_back(plat, oi)
            if oi2 is None or oi2 <= oi: break
            oi = oi2; base_used = plat
        else: break
    if oi is not None:
        thr_f = base_used * 1.12
        steps = 0
        while oi + 1 < ns - 1 and sx[oi+1] <= thr_f and steps < 3:
            oi += 1; steps += 1
    onset = (st[oi] + st[oi+1]) / 2 if oi is not None else (pre_t[-1] + post_t[0]) / 2
    onset = min(max(onset, st[0]), st[-1])
    # --- rise vs step: thirds of the post segment ---
    th = max(1, len(post_x)//3)
    m1 = med(post_x[:th]); m3 = med(post_x[-th:])
    m2 = med(post_x[th:-th]) if len(post_x) - 2*th > 0 else med(post_x)
    if m3 > m1*1.18 and m3 >= m2*0.98 and m2 >= m1*0.95:
        return {"label": "sustained_rise", "onset_time": onset}
    return {"label": "step_stable", "onset_time": onset}

def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    outp = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(outp, exist_ok=True)
    for f in sorted(os.listdir(inp)):
        if f.endswith('.in'):
            with open(os.path.join(inp, f)) as fh:
                d = json.load(fh)
            r = solve(d['timestamps'], d['values'])
            with open(os.path.join(outp, f[:-3] + '.out'), 'w') as fh:
                fh.write(json.dumps(r) + '\n')

if __name__ == '__main__':
    main()
