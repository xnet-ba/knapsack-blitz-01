"""0/1 Knapsack Blitz solver: exact, stdlib only, tuned for CPU time.

Strategy per case (n = usable items, weight <= W, value > 0):
  - n == 0 -> 0 ; sum(weights) <= W -> sum(values)
  - n <= 30 and meet-in-the-middle cheaper than DP -> MITM (C-speed sort+bisect)
  - else vectorized DP over the cheaper dimension (capacity W or total value),
    inner loop pushed into C via map/max/min over list slices.
  - when W is small but n huge, first prune per-weight groups to top-k.
Reads /input/*.in, writes /output/*.out (one line per case).
"""

import os
from bisect import bisect_right
from itertools import repeat
from operator import add

CAP_CELL_BUDGET = 2000000


def dp_capacity(ws, vs, W):
    dp = [0] * (W + 1)
    rp = repeat
    for w, v in zip(ws, vs):
        if w > W or w <= 0:
            continue
        base = dp[: W + 1 - w]
        seg = dp[w:]
        dp[w:] = map(max, seg, map(add, base, rp(v)))
    return dp[W]


def dp_value(ws, vs, W, total_v):
    INF = 10 ** 19
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    rp = repeat
    for w, v in zip(ws, vs):
        if v <= 0 or v > total_v:
            continue
        base = dp[: total_v + 1 - v]
        seg = dp[v:]
        dp[v:] = map(min, seg, map(add, base, rp(w)))
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def meet_in_middle(ws, vs, W):
    n = len(ws)
    h = n // 2
    aw, av = ws[:h], vs[:h]
    bw, bv = ws[h:], vs[h:]
    first = [(0, 0)]
    for w, v in zip(aw, av):
        first += [(a + w, b + v) for a, b in first if a + w <= W]
    second = [(0, 0)]
    for w, v in zip(bw, bv):
        second += [(a + w, b + v) for a, b in second if a + w <= W]
    second.sort()
    fw = []
    fv = []
    best = -1
    for w, v in second:
        if v > best:
            best = v
            fw.append(w)
            fv.append(v)
    br = bisect_right
    ans = 0
    for w, v in first:
        i = br(fw, W - w) - 1
        if i >= 0:
            t = v + fv[i]
            if t > ans:
                ans = t
    return ans


def pareto(ws, vs, W):
    """Exact fallback: non-dominated (weight, value) frontier. Exact."""
    frontier = [(0, 0)]
    for w, v in zip(ws, vs):
        if w > W or v <= 0:
            continue
        new = [(a + w, b + v) for a, b in frontier if a + w <= W]
        merged = []
        i = j = 0
        nf = len(frontier)
        nn = len(new)
        fa = frontier
        # both sorted by weight; merge, equal weights -> keep larger value
        tmp = []
        while i < nf and j < nn:
            if fa[i][0] < new[j][0]:
                tmp.append(fa[i])
                i += 1
            elif fa[i][0] > new[j][0]:
                tmp.append(new[j])
                j += 1
            else:
                tmp.append(fa[i] if fa[i][1] >= new[j][1] else new[j])
                i += 1
                j += 1
        if i < nf:
            tmp.extend(fa[i:])
        if j < nn:
            tmp.extend(new[j:])
        best = -1
        for a, b in tmp:
            if b > best:
                best = b
                merged.append((a, b))
        frontier = merged
    return frontier[-1][1] if frontier else 0


def prune_by_weight(ws, vs, W):
    """Keep, per distinct weight w, only the top floor(W/w) values.

    Any feasible solution uses at most floor(W/w) items of weight w, so an
    optimal one can be chosen among the kept items. Exact.
    """
    groups = {}
    for w, v in zip(ws, vs):
        if w <= 0 or w > W:
            continue
        lst = groups.get(w)
        if lst is None:
            groups[w] = [v]
        else:
            lst.append(v)
    out_w = []
    out_v = []
    for w, lst in groups.items():
        k = W // w
        if k >= len(lst):
            out_w.extend([w] * len(lst))
            out_v.extend(lst)
        else:
            lst.sort(reverse=True)
            out_w.extend([w] * k)
            out_v.extend(lst[:k])
    return out_w, out_v


def solve_case(ws, vs, sw, sv, W):
    n = len(ws)
    if n == 0:
        return 0
    if sw <= W:
        return sv
    cost_w = n * W
    cost_v = n * sv
    cw = cost_w if cost_w <= CAP_CELL_BUDGET else None
    cv = cost_v if cost_v <= CAP_CELL_BUDGET else None
    if n <= 30:
        # 2^(n/2) half-enumerations, each a few Python ops; DP cells are
        # C-speed ops, so MITM wins only when clearly smaller.
        mitm_ops = (1 << (n >> 1)) * 6
        best_dp = 10 ** 30
        if cw is not None and cw < best_dp:
            best_dp = cw
        if cv is not None and cv < best_dp:
            best_dp = cv
        if best_dp == 10 ** 30 or mitm_ops < best_dp:
            return meet_in_middle(ws, vs, W)
        if cw is not None and cw <= best_dp and (cv is None or cw <= cv):
            return dp_capacity(ws, vs, W)
        return dp_value(ws, vs, W, sv)
    if W > 0 and W <= 4096 and n > 3 * W:
        ws, vs = prune_by_weight(ws, vs, W)
        n = len(ws)
        if n == 0:
            return 0
        sw = sum(ws)
        if sw <= W:
            return sum(vs)
        sv = sum(vs)
        cost_w = n * W
        cost_v = n * sv
        cw = cost_w if cost_w <= CAP_CELL_BUDGET else None
        cv = cost_v if cost_v <= CAP_CELL_BUDGET else None
    if cw is not None and (cv is None or cw <= cv):
        return dp_capacity(ws, vs, W)
    if cv is not None:
        return dp_value(ws, vs, W, sv)
    return pareto(ws, vs, W)


def solve_all(nums):
    p = 0
    t = nums[0]
    p = 1
    out = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        ws = []
        vs = []
        sw = 0
        sv = 0
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                ws.append(w)
                vs.append(v)
                sw += w
                sv += v
        out.append(str(solve_case(ws, vs, sw, sv, W)))
    return out


def main():
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
        os.makedirs(out_dir, exist_ok=True)
        if not names:
            return
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                data = f.read().split()
            if not data:
                res = []
            else:
                res = solve_all(list(map(int, data)))
            with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as f:
                if res:
                    f.write(("\n".join(res) + "\n").encode())
    else:
        import sys

        data = sys.stdin.buffer.read().split()
        if data:
            res = solve_all(list(map(int, data)))
            sys.stdout.write("\n".join(res) + ("\n" if res else ""))


if __name__ == "__main__":
    main()
