"""Evaluation metrics & optional faithfulness judge for Master Plan v7.0 Podcast Video.

Exports:
  - evaluate_boundary_f1(predicted_chapters, ground_truth_chapters, *, tolerance_s=30.0)
  - evaluate_podcast_run(out_dir, *, run_faithfulness_judge=False)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

BAN_LIST_PHRASES: tuple[str, ...] = (
    "welcome back",
    "let's dive deep",
    "dive deep into",
    "let's unpack",
    "that's a great point",
    "buckle up",
    "in today's episode",
    "without further ado",
    "game changer",
)

# Strictly compliant JSON schema (ZERO forbidden bounds keys: no minimum/maximum/
# minItems/maxItems/minLength/maxLength/multipleOf/pattern/uniqueItems/additionalProperties).
FAITHFULNESS_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["overall_score", "supported_turns", "flagged_turns", "summary"],
    "properties": {
        "overall_score": {
            "type": "number",
            "description": "Overall factual faithfulness score from 0 to 100 across all evaluated turns.",
        },
        "supported_turns": {
            "type": "integer",
            "description": "Number of evaluated turns fully supported by their cited facts or fair synthesis.",
        },
        "summary": {
            "type": "string",
            "description": "Concise 1-2 sentence audit summary of factual accuracy and any drift.",
        },
        "flagged_turns": {
            "type": "array",
            "description": "Turns that contain unsupported numeric claims, fabricated facts, or distortions.",
            "items": {
                "type": "object",
                "required": ["turn_id", "verdict", "reason"],
                "properties": {
                    "turn_id": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": ["supported", "minor_extrapolation", "unsupported_claim", "number_mismatch"],
                    },
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


def _extract_chapter_start(ch: dict[str, Any]) -> float | None:
    for key in ("start_s", "start", "t_s", "t"):
        val = ch.get(key)
        if val is not None and val != "":
            try:
                f = float(val)
                if f >= 0.0:
                    return f
            except (TypeError, ValueError):
                continue
    return None


def _extract_interior_boundaries(chapters: list[dict[str, Any]]) -> list[float]:
    """Return sorted, deduplicated interior chapter boundary timestamps (excluding t≈0)."""
    starts: list[float] = []
    for ch in chapters or []:
        if not isinstance(ch, dict):
            continue
        st = _extract_chapter_start(ch)
        if st is not None:
            starts.append(st)
    if len(starts) <= 1:
        return []
    starts.sort()
    # Skip the initial chapter start (index 0) and any near-duplicate boundaries (< 1s apart)
    interior: list[float] = []
    for ts in starts[1:]:
        if ts <= 0.5:
            continue
        if interior and abs(ts - interior[-1]) < 1.0:
            continue
        interior.append(ts)
    return interior


def evaluate_boundary_f1(
    predicted_chapters: list[dict[str, Any]],
    ground_truth_chapters: list[dict[str, Any]],
    *,
    tolerance_s: float = 30.0,
) -> dict[str, float]:
    """Compute Precision, Recall, and F1 @ ±tolerance_s on interior chapter boundaries.

    Uses exact 1-to-1 optimal matching on sorted 1D boundary timestamps (two-pointer
    sweep, which yields a maximum-cardinality matching for uniform-radius intervals).
    """
    tol = max(0.0, float(tolerance_s))
    pred = _extract_interior_boundaries(predicted_chapters)
    gt = _extract_interior_boundaries(ground_truth_chapters)

    if not pred and not gt:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "tp": 0.0,
            "pred_count": 0.0,
            "gt_count": 0.0,
            "tolerance_s": tol,
            "mean_abs_error_s": 0.0,
        }
    if not pred or not gt:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0.0,
            "pred_count": float(len(pred)),
            "gt_count": float(len(gt)),
            "tolerance_s": tol,
            "mean_abs_error_s": 0.0,
        }

    # Optimal two-pointer matching on sorted timestamps
    i = 0
    j = 0
    matched_errors: list[float] = []
    while i < len(pred) and j < len(gt):
        diff = pred[i] - gt[j]
        if abs(diff) <= tol:
            # If the next pred is even closer to gt[j] while pred[i] doesn't help anything earlier,
            # standard greedy left-to-right on sorted intervals is already cardinality-optimal;
            # pick the pair and advance both pointers.
            matched_errors.append(abs(diff))
            i += 1
            j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1

    tp = len(matched_errors)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gt) if gt else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    mae = (sum(matched_errors) / tp) if tp > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": float(tp),
        "pred_count": float(len(pred)),
        "gt_count": float(len(gt)),
        "tolerance_s": tol,
        "mean_abs_error_s": round(mae, 3),
    }


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _probe_media_durations(path: Path) -> dict[str, Any]:
    """Probe media file streams and container duration via ffprobe."""
    if not path.is_file() or not shutil.which("ffprobe"):
        return {}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,duration,width,height",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            return {}
        data = json.loads(res.stdout or "{}")
    except Exception:
        return {}

    out: dict[str, Any] = {}
    fmt = data.get("format") or {}
    if fmt.get("duration") not in (None, "", "N/A"):
        try:
            out["format_duration_s"] = float(fmt["duration"])
        except (TypeError, ValueError):
            pass

    for st in data.get("streams") or []:
        if not isinstance(st, dict):
            continue
        ctype = st.get("codec_type")
        dur_raw = st.get("duration")
        dur_val: float | None = None
        if dur_raw not in (None, "", "N/A"):
            try:
                dur_val = float(dur_raw)
            except (TypeError, ValueError):
                dur_val = None
        if ctype == "video":
            if dur_val is not None:
                out["video_duration_s"] = dur_val
            if st.get("width") and st.get("height"):
                out["width"] = int(st["width"])
                out["height"] = int(st["height"])
        elif ctype == "audio":
            if dur_val is not None:
                out["audio_duration_s"] = dur_val
    return out


def _collect_map_facts(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all atomic facts keyed by fact_id from ``understanding/*.json``."""
    facts: dict[str, dict[str, Any]] = {}
    und_dir = out_dir / "understanding"
    if not und_dir.is_dir():
        return facts
    for fp in sorted(und_dir.glob("*.json")):
        doc = _load_json_safe(fp)
        seg_start = float(doc.get("start_s") or 0.0)
        for af in doc.get("atomic_facts") or []:
            if not isinstance(af, dict):
                continue
            fid = str(af.get("fact_id") or "").strip()
            if not fid:
                continue
            try:
                t_val = float(af.get("t")) if af.get("t") is not None else seg_start
            except (TypeError, ValueError):
                t_val = seg_start
            facts[fid] = {
                "fact_id": fid,
                "claim": str(af.get("claim") or ""),
                "numbers": list(af.get("numbers") or []),
                "t": t_val,
                "seg_id": str(doc.get("seg_id") or fp.stem),
            }
    return facts


def _run_offline_faithfulness_judge(
    turns: list[dict[str, Any]],
    facts_by_id: dict[str, dict[str, Any]],
    video_title: str,
) -> dict[str, Any]:
    """Run one batched offline Claude Sonnet 5.5 (effort='low') faithfulness audit."""
    if not turns:
        return {"ran": False, "error": "no turns to evaluate"}
    try:
        from studio.claude_sdk_engine import query_claude_sdk_json
    except Exception as exc:
        return {"ran": False, "error": f"claude_sdk_engine unavailable: {exc}"}

    turn_blocks: list[str] = []
    for t in turns:
        tid = str(t.get("turn_id") or "")
        spk = str(t.get("speaker_name") or t.get("speaker") or "")
        txt = str(t.get("text") or "").strip()
        cited = [str(f) for f in (t.get("cited_fact_ids") or []) if f]
        cited_lines = []
        for fid in cited:
            finfo = facts_by_id.get(fid)
            if finfo:
                nums = f" [nums: {', '.join(map(str, finfo['numbers']))}]" if finfo.get("numbers") else ""
                cited_lines.append(f"    - {fid} (@{finfo['t']:.0f}s): {finfo['claim']}{nums}")
            else:
                cited_lines.append(f"    - {fid}: (fact_id not found in map understanding)")
        block = f"{tid} ({spk}): \"{txt}\""
        if cited_lines:
            block += "\n  Cited facts:\n" + "\n".join(cited_lines)
        else:
            block += "\n  Cited facts: (none — conversational transition/reaction)"
        turn_blocks.append(block)

    system_prompt = (
        "You are a strict factual faithfulness auditor for a 2-host educational podcast script. "
        "Check every dialogue turn against its cited facts. Flag any turn that invents specific "
        "numbers, distorts claims, or asserts ungrounded technical facts. Allow normal "
        "conversational reactions, transitions, and accurate synthesis of the cited facts."
    )
    user_prompt = (
        f"Video title: {video_title}\n"
        f"Total turns: {len(turns)}\n\n"
        "Audit each turn below against its cited facts and return the JSON verdict:\n\n"
        + "\n\n".join(turn_blocks)
    )

    try:
        res = query_claude_sdk_json(
            user_prompt,
            FAITHFULNESS_JUDGE_SCHEMA,
            system_prompt=system_prompt,
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=120.0,
        )
        return {"ran": True, "model": "claude-sonnet-5-5", "effort": "low", "result": res}
    except Exception as exc:
        return {"ran": False, "model": "claude-sonnet-5-5", "error": str(exc)[:300]}


def evaluate_podcast_run(
    out_dir: Path | str,
    *,
    run_faithfulness_judge: bool = False,
) -> dict[str, Any]:
    """Evaluate a completed ``podcast_v7`` output directory with deterministic checks
    and an optional batched faithfulness judge.
    """
    out_path = Path(out_dir)
    segments_doc = _load_json_safe(out_path / "segments.json")
    blueprint = _load_json_safe(out_path / "blueprint.json")
    turns_doc = _load_json_safe(out_path / "podcast_turns.json")
    timings_doc = _load_json_safe(out_path / "turn_timings.json")
    manifest = _load_json_safe(out_path / "podcast_manifest.json")

    facts_by_id = _collect_map_facts(out_path)
    turns: list[dict[str, Any]] = list(
        timings_doc.get("turns")
        or turns_doc.get("turns")
        or manifest.get("turns")
        or []
    )
    pillars: list[dict[str, Any]] = list(
        blueprint.get("pillars") or manifest.get("pillars") or []
    )
    callbacks: list[dict[str, Any]] = list(
        blueprint.get("callbacks") or manifest.get("callbacks") or []
    )

    # Determine source video duration
    duration_s = float(
        segments_doc.get("duration_s")
        or blueprint.get("duration_s")
        or manifest.get("duration_s")
        or 0.0
    )
    if duration_s <= 0.0 and facts_by_id:
        duration_s = max(float(f.get("t") or 0.0) for f in facts_by_id.values())
    if duration_s <= 0.0 and turns:
        ts_vals = [float(t.get("source_t_s") or 0.0) for t in turns if t.get("source_t_s") is not None]
        if ts_vals:
            duration_s = max(ts_vals)

    # 1. Quartile coverage (Q1..Q4) via cited facts (and source_t_s fallback)
    cited_fact_ids: set[str] = set()
    cited_timestamps: list[float] = []
    for t in turns:
        for fid in t.get("cited_fact_ids") or []:
            if fid:
                cited_fact_ids.add(str(fid))
    for sl in blueprint.get("slides") or []:
        if isinstance(sl, dict):
            for fid in sl.get("fact_ids") or []:
                if fid:
                    cited_fact_ids.add(str(fid))
    for cb in callbacks:
        if isinstance(cb, dict):
            for k in ("source_fact_id", "target_fact_id"):
                if cb.get(k):
                    cited_fact_ids.add(str(cb[k]))

    for fid in cited_fact_ids:
        finfo = facts_by_id.get(fid)
        if finfo is not None:
            cited_timestamps.append(float(finfo["t"]))
    if not cited_timestamps:
        for t in turns:
            if t.get("source_t_s") is not None:
                try:
                    cited_timestamps.append(float(t["source_t_s"]))
                except (TypeError, ValueError):
                    pass

    q_counts = {"Q1": 0, "Q2": 0, "Q3": 0, "Q4": 0}
    if duration_s > 0.0:
        for ts in cited_timestamps:
            frac = max(0.0, min(0.999999, ts / duration_s))
            q_idx = min(3, int(frac * 4))
            q_counts[f"Q{q_idx + 1}"] += 1

    covered_q = sum(1 for v in q_counts.values() if v > 0)
    quartile_coverage = {
        "covered_count": covered_q,
        "coverage_ratio": round(covered_q / 4.0, 4),
        "quartiles": q_counts,
        "unique_cited_facts": len(cited_fact_ids),
        "resolved_fact_timestamps": len(cited_timestamps),
        "duration_s": round(duration_s, 2),
    }

    # 2. Grounded callbacks (count & 100% backward validity)
    pillar_order: dict[str, int] = {}
    for idx, p in enumerate(pillars):
        if isinstance(p, dict) and p.get("pillar_id"):
            pillar_order[str(p["pillar_id"])] = idx
    # COVER sits before P1; RECAP sits after the last pillar
    pillar_order.setdefault("COVER", -1)
    pillar_order.setdefault("RECAP", len(pillars))

    bp_valid = 0
    bp_invalid_reasons: list[str] = []
    for cb in callbacks:
        if not isinstance(cb, dict):
            continue
        from_p = str(cb.get("from_pillar") or "")
        rec_p = str(cb.get("recalls_pillar") or "")
        sfid = str(cb.get("source_fact_id") or "")
        tfid = str(cb.get("target_fact_id") or "")
        order_ok = (
            from_p in pillar_order
            and rec_p in pillar_order
            and pillar_order[from_p] > pillar_order[rec_p]
        )
        facts_ok = True
        if facts_by_id and (sfid or tfid):
            facts_ok = sfid in facts_by_id and tfid in facts_by_id
            if facts_ok and facts_by_id[tfid]["t"] >= facts_by_id[sfid]["t"]:
                # Allow backward pillar order even if facts share timestamp, only flag strict forward jump
                if facts_by_id[tfid]["t"] > facts_by_id[sfid]["t"] + 1.0:
                    facts_ok = False
        if order_ok and facts_ok:
            bp_valid += 1
        else:
            bp_invalid_reasons.append(f"{cb.get('cb_id', '?')}: {from_p}->{rec_p}")

    dlg_cb_total = 0
    dlg_cb_valid = 0
    for t in turns:
        ref_p = t.get("callback_ref_pillar_id")
        if not ref_p:
            continue
        dlg_cb_total += 1
        cur_p = str(t.get("pillar_id") or "")
        ref_s = str(ref_p)
        if cur_p in pillar_order and ref_s in pillar_order and pillar_order[ref_s] < pillar_order[cur_p]:
            dlg_cb_valid += 1

    total_cb = len(callbacks) + dlg_cb_total
    valid_cb = bp_valid + dlg_cb_valid
    grounded_callbacks = {
        "blueprint_count": len(callbacks),
        "blueprint_valid_count": bp_valid,
        "dialogue_count": dlg_cb_total,
        "dialogue_valid_count": dlg_cb_valid,
        "all_backward_valid": (valid_cb == total_cb),
        "valid_ratio": round((valid_cb / total_cb), 4) if total_cb > 0 else 1.0,
        "invalid_details": bp_invalid_reasons,
    }

    # 3. Host balance (Maya vs Liam word share)
    maya_words = 0
    liam_words = 0
    maya_turns = 0
    liam_turns = 0
    turn_word_counts: list[int] = []
    ban_hits: list[dict[str, str]] = []

    for idx, t in enumerate(turns):
        txt = str(t.get("text") or "").strip()
        words = re.findall(r"\b[\w']+\b", txt)
        wc = len(words)
        turn_word_counts.append(wc)
        spk = str(t.get("speaker") or "").upper()
        spk_name = str(t.get("speaker_name") or "").lower()
        if spk == "A" or "maya" in spk_name:
            maya_words += wc
            maya_turns += 1
        elif spk == "B" or "liam" in spk_name:
            liam_words += wc
            liam_turns += 1

        low = txt.lower()
        tid = str(t.get("turn_id") or f"T{idx + 1:02d}")
        for phrase in BAN_LIST_PHRASES:
            if phrase in low:
                ban_hits.append({"turn_id": tid, "phrase": phrase})

    total_words = maya_words + liam_words
    maya_share = (maya_words / total_words) if total_words > 0 else 0.0
    liam_share = (liam_words / total_words) if total_words > 0 else 0.0
    host_balance = {
        "maya_words": maya_words,
        "liam_words": liam_words,
        "total_words": total_words,
        "maya_turns": maya_turns,
        "liam_turns": liam_turns,
        "maya_share": round(maya_share, 4),
        "liam_share": round(liam_share, 4),
        "balanced": (0.35 <= maya_share <= 0.65) if total_words > 0 else False,
    }

    # 4. Ban list hits & max turn words
    ban_list_hits = {
        "count": len(ban_hits),
        "hits": ban_hits,
    }
    max_turn_words = max(turn_word_counts) if turn_word_counts else 0
    avg_turn_words = round(sum(turn_word_counts) / len(turn_word_counts), 2) if turn_word_counts else 0.0

    # 5. Media checks: mp4_exists & av_sync_drift_ms via ffprobe
    mp4_path = out_path / "final.mp4"
    mp3_path = out_path / "podcast.mp3"
    mp4_exists = mp4_path.is_file() and mp4_path.stat().st_size > 0
    mp3_exists = mp3_path.is_file() and mp3_path.stat().st_size > 0

    mp4_probe = _probe_media_durations(mp4_path) if mp4_exists else {}
    mp3_probe = _probe_media_durations(mp3_path) if mp3_exists else {}

    v_dur = mp4_probe.get("video_duration_s") or mp4_probe.get("format_duration_s")
    a_dur = mp4_probe.get("audio_duration_s") or mp4_probe.get("format_duration_s")
    mp3_dur = mp3_probe.get("audio_duration_s") or mp3_probe.get("format_duration_s")

    drifts_ms: list[float] = []
    if v_dur is not None and a_dur is not None:
        drifts_ms.append(abs(float(v_dur) - float(a_dur)) * 1000.0)
    if v_dur is not None and mp3_dur is not None:
        drifts_ms.append(abs(float(v_dur) - float(mp3_dur)) * 1000.0)
    av_sync_drift_ms = round(max(drifts_ms), 2) if drifts_ms else None

    report: dict[str, Any] = {
        "out_dir": str(out_path),
        "quartile_coverage": quartile_coverage,
        "grounded_callbacks": grounded_callbacks,
        "host_balance": host_balance,
        "ban_list_hits": ban_list_hits,
        "max_turn_words": max_turn_words,
        "avg_turn_words": avg_turn_words,
        "turn_count": len(turns),
        "pillar_count": len(pillars),
        "av_sync_drift_ms": av_sync_drift_ms,
        "mp4_exists": mp4_exists,
        "mp3_exists": mp3_exists,
        "media_probe": {
            "mp4": mp4_probe,
            "mp3": mp3_probe,
        },
    }

    if run_faithfulness_judge:
        title = str(
            manifest.get("video_title")
            or blueprint.get("video_title")
            or segments_doc.get("video_title")
            or out_path.parent.name
        )
        report["faithfulness_judge"] = _run_offline_faithfulness_judge(
            turns, facts_by_id, title
        )

    return report


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m studio.podcast_eval",
        description="Evaluate a v7.0 podcast_v7 run directory.",
    )
    parser.add_argument("out_dir", help="Path to runs/<slug>/podcast_v7")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Also run offline batched Claude Sonnet 5.5 faithfulness judge",
    )
    args = parser.parse_args(argv)
    report = evaluate_podcast_run(args.out_dir, run_faithfulness_judge=args.judge)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
