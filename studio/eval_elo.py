"""Bradley-Terry Elo rating engine and Human-vs-LLM judge calibration metrics.

Pure-stdlib implementation providing:
1. Iterative Minorization-Maximization (MM) Bradley-Terry MLE solver with a
   symmetric 0.1 ghost-tie prior against a virtual average player so 100%-win
   and 0%-win players remain finite and well-behaved, plus disconnected components
   converge uniquely.
2. Deterministic bootstrap 95% confidence intervals (ci_low, ci_high, ci_half).
3. Order-invariant Human-vs-LLM pairwise agreement (exact %, non-tie %,
   Cohen's kappa, calibration status, and recent disagreements).
"""
from __future__ import annotations

import math
import random
from typing import Any


def _norm_winner(val: Any) -> str | None:
    """Normalize winner representation to 'A', 'B', 'tie', or None."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("a", "left"):
        return "A"
    if s in ("b", "right"):
        return "B"
    if s in ("tie", "draw", "t"):
        return "tie"
    return None


def _flip_winner(winner: str) -> str:
    """Flip 'A' <-> 'B' when swapping pair order; 'tie' stays 'tie'."""
    if winner == "A":
        return "B"
    if winner == "B":
        return "A"
    return "tie"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile on a non-empty pre-sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _solve_bradley_terry_mm(
    players: list[str],
    valid_matches: list[tuple[str, str, str]],
    *,
    base_elo: float = 1500.0,
    scale: float = 400.0,
    prior_tie: float = 0.1,
    max_iter: int = 500,
    tol: float = 1e-11,
) -> dict[str, float]:
    """Run iterative MM Bradley-Terry MLE with a virtual average player prior."""
    n_players = len(players)
    if n_players == 0:
        return {}
    if n_players == 1:
        return {players[0]: float(base_elo)}

    idx_of = {p: i for i, p in enumerate(players)}
    # Index n_players is the virtual average player V.
    v_idx = n_players
    m_total = n_players + 1

    wins_mat: list[list[float]] = [[0.0] * m_total for _ in range(m_total)]
    total_mat: list[list[float]] = [[0.0] * m_total for _ in range(m_total)]

    half_prior = prior_tie * 0.5
    for i in range(n_players):
        wins_mat[i][v_idx] = half_prior
        wins_mat[v_idx][i] = half_prior
        total_mat[i][v_idx] = prior_tie
        total_mat[v_idx][i] = prior_tie

    for pa, pb, winner in valid_matches:
        ia = idx_of.get(pa)
        ib = idx_of.get(pb)
        if ia is None or ib is None or ia == ib:
            continue
        if winner == "A":
            wins_mat[ia][ib] += 1.0
        elif winner == "B":
            wins_mat[ib][ia] += 1.0
        else:
            wins_mat[ia][ib] += 0.5
            wins_mat[ib][ia] += 0.5
        total_mat[ia][ib] += 1.0
        total_mat[ib][ia] += 1.0

    w_totals = [sum(wins_mat[i]) for i in range(m_total)]
    neighbors: list[list[tuple[int, float]]] = [
        [(j, total_mat[i][j]) for j in range(m_total) if j != i and total_mat[i][j] > 0.0]
        for i in range(m_total)
    ]

    gamma = [1.0] * m_total
    for _ in range(max_iter):
        gamma_new = [1.0] * m_total
        for i in range(m_total):
            denom = 0.0
            gi = gamma[i]
            for j, n_ij in neighbors[i]:
                denom += n_ij / (gi + gamma[j])
            gamma_new[i] = (w_totals[i] / denom) if denom > 0.0 else gi

        # Renormalize to keep geometric mean = 1.0 and avoid overflow/underflow.
        log_mean = sum(math.log(max(g, 1e-300)) for g in gamma_new) / m_total
        norm_factor = math.exp(log_mean)
        gamma_new = [max(g / norm_factor, 1e-300) for g in gamma_new]

        max_delta = max(
            abs(math.log(gamma_new[i]) - math.log(max(gamma[i], 1e-300)))
            for i in range(m_total)
        )
        gamma = gamma_new
        if max_delta < tol:
            break

    log10_real = [math.log10(max(gamma[i], 1e-300)) for i in range(n_players)]
    mean_log10 = sum(log10_real) / n_players
    return {
        players[i]: base_elo + scale * (log10_real[i] - mean_log10)
        for i in range(n_players)
    }


def compute_bradley_terry_ratings(
    matches: list[dict[str, Any]],
    *,
    base_elo: float = 1500.0,
    scale: float = 400.0,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute Bradley-Terry Elo ratings and bootstrap 95% CIs from pairwise matches.

    Each match dict expects:
      - player_a: str (version_tag or snapshot label)
      - player_b: str
      - winner: "A" | "B" | "tie"

    Returns a list sorted descending by `elo`:
      [{player, elo, ci_low, ci_high, ci_half, wins, losses, ties, matches, win_rate}]
    """
    if not matches:
        return []

    valid_matches: list[tuple[str, str, str]] = []
    stats: dict[str, dict[str, int]] = {}

    def _ensure_player(name: str) -> None:
        if name not in stats:
            stats[name] = {"wins": 0, "losses": 0, "ties": 0, "matches": 0}

    for m in matches:
        if not isinstance(m, dict):
            continue
        pa = str(m.get("player_a") or "").strip()
        pb = str(m.get("player_b") or "").strip()
        w = _norm_winner(m.get("winner"))
        if not pa or not pb or w is None:
            continue

        _ensure_player(pa)
        _ensure_player(pb)
        if pa == pb:
            continue

        valid_matches.append((pa, pb, w))
        stats[pa]["matches"] += 1
        stats[pb]["matches"] += 1
        if w == "A":
            stats[pa]["wins"] += 1
            stats[pb]["losses"] += 1
        elif w == "B":
            stats[pb]["wins"] += 1
            stats[pa]["losses"] += 1
        else:
            stats[pa]["ties"] += 1
            stats[pb]["ties"] += 1

    players = sorted(stats.keys())
    if not players:
        return []

    point_elos = _solve_bradley_terry_mm(
        players,
        valid_matches,
        base_elo=base_elo,
        scale=scale,
    )

    boot_elos: dict[str, list[float]] = {p: [] for p in players}
    if n_bootstrap > 0 and valid_matches:
        rng = random.Random(seed)
        k_matches = len(valid_matches)
        for _ in range(n_bootstrap):
            sample = rng.choices(valid_matches, k=k_matches)
            sample_players = sorted({p for pa, pb, _ in sample for p in (pa, pb)})
            sample_elos = _solve_bradley_terry_mm(
                sample_players,
                sample,
                base_elo=base_elo,
                scale=scale,
            )
            for p, val in sample_elos.items():
                boot_elos[p].append(val)

    rows: list[dict[str, Any]] = []
    for p in players:
        elo_val = point_elos.get(p, float(base_elo))
        samples = sorted(boot_elos[p]) if boot_elos[p] else [elo_val]
        ci_low = round(_percentile(samples, 2.5), 1)
        ci_high = round(_percentile(samples, 97.5), 1)
        ci_half = round((ci_high - ci_low) / 2.0, 1)

        st = stats[p]
        m_cnt = st["matches"]
        w_cnt = st["wins"]
        t_cnt = st["ties"]
        win_rate = ((w_cnt + 0.5 * t_cnt) / m_cnt * 100.0) if m_cnt > 0 else 0.0

        rows.append(
            {
                "player": p,
                "elo": round(elo_val, 1),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_half": ci_half,
                "wins": w_cnt,
                "losses": st["losses"],
                "ties": t_cnt,
                "matches": m_cnt,
                "win_rate": round(win_rate, 1),
            }
        )

    rows.sort(key=lambda r: (-r["elo"], -r["wins"], r["player"]))
    return rows


def _canonicalize_pair_record(rec: dict[str, Any]) -> tuple[tuple[str, str, str], str, dict[str, Any]] | None:
    """Canonicalize a match/vote record onto sorted (snapshot_a, snapshot_b, vertical)."""
    if not isinstance(rec, dict):
        return None
    sa = str(rec.get("snapshot_a") or rec.get("snapshot_a_id") or "").strip()
    sb = str(rec.get("snapshot_b") or rec.get("snapshot_b_id") or "").strip()
    vertical = str(rec.get("vertical") or "").strip().lower()
    winner = _norm_winner(rec.get("winner"))
    if not sa or not sb or not vertical or winner is None:
        return None

    if sa <= sb:
        return (sa, sb, vertical), winner, rec
    return (sb, sa, vertical), _flip_winner(winner), rec


def compute_human_judge_agreement(
    llm_matches: list[dict[str, Any]],
    human_votes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute order-invariant agreement metrics between LLM matches and human votes.

    Matches pairs on `(snapshot_a, snapshot_b, vertical)` in an order-invariant
    manner (flipping 'A' <-> 'B' when comparing opposite pair orders).
    """
    llm_by_pair: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for idx, rec in enumerate(llm_matches or []):
        parsed = _canonicalize_pair_record(rec)
        if parsed is None:
            continue
        key, winner, raw = parsed
        ts = str(raw.get("created_at") or raw.get("timestamp") or f"{idx:08d}")
        rationale = str(raw.get("rationale") or raw.get("reason") or "")
        prev = llm_by_pair.get(key)
        if prev is None or ts >= prev[2]:
            llm_by_pair[key] = (winner, rationale, ts)

    human_by_pair: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    for idx, rec in enumerate(human_votes or []):
        parsed = _canonicalize_pair_record(rec)
        if parsed is None:
            continue
        key, winner, raw = parsed
        ts = str(raw.get("created_at") or raw.get("timestamp") or f"{idx:08d}")
        note = str(raw.get("note") or raw.get("human_note") or "")
        prev = human_by_pair.get(key)
        if prev is None or ts >= prev[2]:
            human_by_pair[key] = (winner, note, ts)

    overlap_keys = [k for k in human_by_pair if k in llm_by_pair]
    overlap_pairs = len(overlap_keys)
    if overlap_pairs == 0:
        return {
            "overlap_pairs": 0,
            "exact_agreement_pct": 0.0,
            "non_tie_agreement_pct": 0.0,
            "cohen_kappa": 0.0,
            "calibration_status": "need_more_votes",
            "disagreements": [],
        }

    labels = ("A", "B", "tie")
    h_counts = {c: 0 for c in labels}
    l_counts = {c: 0 for c in labels}
    exact_agree = 0
    non_tie_total = 0
    non_tie_agree = 0
    disagreements_with_ts: list[tuple[str, dict[str, Any]]] = []

    for key in overlap_keys:
        sa, sb, vertical = key
        h_win, h_note, h_ts = human_by_pair[key]
        l_win, l_rat, l_ts = llm_by_pair[key]
        h_counts[h_win] += 1
        l_counts[l_win] += 1

        if h_win == l_win:
            exact_agree += 1
        else:
            disagreements_with_ts.append(
                (
                    max(h_ts, l_ts),
                    {
                        "vertical": vertical,
                        "snapshot_a": sa,
                        "snapshot_b": sb,
                        "human_winner": h_win,
                        "llm_winner": l_win,
                        "human_note": h_note,
                        "llm_rationale": l_rat,
                    },
                )
            )

        if h_win in ("A", "B") and l_win in ("A", "B"):
            non_tie_total += 1
            if h_win == l_win:
                non_tie_agree += 1

    exact_pct = round((exact_agree / overlap_pairs) * 100.0, 1)
    non_tie_pct = round(
        (non_tie_agree / non_tie_total) * 100.0 if non_tie_total > 0 else 0.0,
        1,
    )

    p_o = exact_agree / overlap_pairs
    p_e = sum(
        (h_counts[c] / overlap_pairs) * (l_counts[c] / overlap_pairs) for c in labels
    )
    denom = 1.0 - p_e
    cohen_kappa = round(((p_o - p_e) / denom) if abs(denom) > 1e-12 else 0.0, 3)

    if overlap_pairs < 5:
        calibration_status = "need_more_votes"
    elif non_tie_pct >= 80.0 or exact_pct >= 75.0:
        calibration_status = "aligned"
    else:
        calibration_status = "needs_tuning"

    disagreements_with_ts.sort(key=lambda item: item[0], reverse=True)
    disagreements = [item[1] for item in disagreements_with_ts[:10]]

    return {
        "overlap_pairs": overlap_pairs,
        "exact_agreement_pct": exact_pct,
        "non_tie_agreement_pct": non_tie_pct,
        "cohen_kappa": cohen_kappa,
        "calibration_status": calibration_status,
        "disagreements": disagreements,
    }
