"""Predictive failure awareness: does posterior disagreement predict failures before they happen?

Runs the final rule (rate-s16) in hazard games, unchanged. Before every executed action it also
estimates, from 16 programs sampled with a *separate* random stream (so the policy's own choices and
all published numbers are unaffected):
  p_surprise = fraction of sampled programs whose predicted outcome differs from the plan program's
  p_hazard   = fraction of sampled programs that predict this action steps onto a hazard
and logs them with what actually happened. Usage: python3 calibration.py <seed> <n_games> <K> <T> <cost>
"""
import json
import sys

import numpy as np

import pilot2 as P


def run_logged(grid, start, true, H0, rng, log_rng, log, ns=16):
    P.START = start
    pos, H, n, queue, chosen = start, list(H0), 0, [], None
    while n < P.CAP:
        if not queue:
            best = P.robust_plan(grid, pos, H, rng, ns, rate=True)
            queue, chosen = best if best else ([int(rng.integers(4))], H[0])
        a = queue[0]
        pred = P.step(grid, pos, a, chosen)
        # --- measurement only (separate RNG) ---
        S = H if len(H) <= ns else [H[i] for i in log_rng.choice(len(H), ns, replace=False)]
        outs = [P.step(grid, pos, a, g) for g in S]
        p_surprise = sum(o != pred for o in outs) / len(S)
        p_hazard = sum(P.is_hazard(grid, pos, a, g) for g in S) / len(S)
        # --------------------------------------
        hazard = P.is_hazard(grid, pos, a, true)
        obs = P.step(grid, pos, a, true)
        n += 1 + (P.HAZARD_COST if hazard else 0)
        H = [h for h in H if P.step(grid, pos, a, h) == obs] or H
        log.append((p_surprise, p_hazard, int(obs != pred), int(hazard)))
        if obs != pred:
            queue = []
        else:
            queue.pop(0)
        pos, win = obs
        if win:
            return n, True
    return n, False


def main(seed, n_games, K, T, cost):
    P.HAZARD_COST = cost
    H0 = P.hyps(K, T, True)
    rng = np.random.default_rng(seed)
    games = [P.make_game(rng, K, T, H0) for _ in range(n_games)]
    log, res = [], []
    for i, (g, s, t) in enumerate(games):
        n, ok = run_logged(g, s, t, H0, np.random.default_rng(seed * 1000 + i),
                           np.random.default_rng(10**6 + seed * 1000 + i), log)
        res.append((n, ok))
    json.dump({"H": len(H0), "results": res, "log": log}, sys.stdout)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
