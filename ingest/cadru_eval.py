#!/usr/bin/env python3
"""Benchmark pentru Cadru: cât de fidelă e structura extrasă față de video.

Etalon obiectiv: capitolele puse de autor pe YouTube (yt-dlp le citește fără să descarce video-ul).
Fără etalon, tot se verifică acoperirea, ordinea și dacă cifrele de pe slide-uri chiar apar în sursă.

    python3 cadru_eval.py truth "<link youtube>"                     # capitolele autorului
    python3 cadru_eval.py score structura.json --url "<link>"        # un video
    python3 cadru_eval.py report rezultate/                          # tabel peste tot folderul
                                                                     # (rezultate/<nume>.json + rezultate/<nume>.url)
Fișierul structura.json e cel din pachetul .zip descărcat din Cadru.
"""
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

TOL = (10, 30)                      # toleranța în secunde la potrivirea granițelor


def truth(url: str) -> list[dict]:
    """Capitolele oficiale, din metadatele YouTube (nu descarcă video-ul)."""
    r = subprocess.run(["yt-dlp", "--no-warnings", "--skip-download", "--dump-json", "--", url],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "yt-dlp a eșuat").strip().splitlines()[-1][:200])
    meta = json.loads(r.stdout)
    return [{"start": float(c["start_time"]), "title": c.get("title", "")} for c in (meta.get("chapters") or [])]


def boundaries(starts: list[float]) -> list[float]:
    return [s for s in starts if s > 1]          # începutul video-ului nu e o graniță: o nimerește oricine


def match(ours: list[float], gold: list[float], tol: float) -> tuple[int, list[float]]:
    """Potrivire unu-la-unu, cea mai apropiată întâi; întoarce câte s-au potrivit și abaterile."""
    free, hits, errs = list(gold), 0, []
    for o in ours:
        if not free:
            break
        g = min(free, key=lambda g: abs(g - o))
        if abs(g - o) <= tol:
            free.remove(g); hits += 1; errs.append(abs(g - o))
    return hits, errs


def numbers(text: str) -> set[str]:
    """Cifrele dintr-un text, normalizate (fără separatori), ca să poată fi căutate în sursă."""
    out = set()
    for m in re.findall(r"\d[\d  .,]*\d|\d", text or ""):
        n = re.sub(r"[  .,]", "", m)
        if len(n) >= 2:                          # „1" sau „3" apar peste tot: nu spun nimic
            out.add(n)
    return out


def score(pkg: dict, gold: list[dict] | None) -> dict:
    dur = float(pkg.get("video", {}).get("durata_s") or 0)
    chs = pkg.get("capitole") or []
    ideas = [i for c in chs for i in (c.get("idei") or [])]
    skips = pkg.get("sarite") or []
    out: dict = {"durata": round(dur), "capitole": len(chs), "slide_uri": len(ideas),
                 "sarite_s": round(sum(k["end_s"] - k["start_s"] for k in skips))}

    # --- structura, față de capitolele autorului
    if gold:
        ours, g = boundaries([c["start_s"] for c in chs]), boundaries([c["start"] for c in gold])
        out["capitole_autor"] = len(gold)
        for tol in TOL:
            hits, errs = match(ours, g, tol)
            p = hits / len(ours) if ours else 0
            r = hits / len(g) if g else 0
            out[f"F1@{tol}s"] = round(2 * p * r / (p + r), 3) if p + r else 0.0
            if tol == TOL[0]:
                out["precizie"], out["acoperire"] = round(p, 3), round(r, 3)
                out["abatere_s"] = round(statistics.mean(errs), 1) if errs else None

    # --- acoperire: cât din video ajunge în slide-uri, și unde sunt găurile
    covered = sorted((i["start_s"], i["end_s"]) for i in ideas)
    merged: list[list[float]] = []
    for a, b in covered:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out["acoperit_%"] = round(100 * sum(b - a for a, b in merged) / dur) if dur else 0
    gaps, prev = [], 0.0
    for a, b in merged:
        if a - prev > 120:
            gaps.append((round(prev), round(a)))
        prev = max(prev, b)
    if dur - prev > 120:
        gaps.append((round(prev), round(dur)))
    out["gauri_2min"] = len(gaps)
    out["gauri"] = gaps[:5]

    # --- ordinea și poziția cadrelor
    out["ordine_ok"] = all(ideas[i]["start_s"] <= ideas[i + 1]["start_s"] + .01 for i in range(len(ideas) - 1))
    inside = sum(1 for i in ideas if i["start_s"] - 2 <= i["cadru_la_s"] <= i["end_s"] + 2)
    out["cadru_in_interval_%"] = round(100 * inside / len(ideas)) if ideas else 0

    # --- invenție: cifrele de pe slide trebuie să existe în sursa acelui slide
    tot = found = 0
    for i in ideas:
        src = numbers(" ".join(str(i.get(k) or "") for k in ("transcript", "pe_ecran", "pe_cadru")))
        for n in numbers(" ".join(str(i.get(k) or "") for k in ("titlu", "idee"))):
            tot += 1
            found += n in src or any(n in s for s in src)
    out["cifre_verificate"] = tot
    out["cifre_sustinute_%"] = round(100 * found / tot) if tot else None
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    cmd, arg = sys.argv[1], sys.argv[2]
    url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else None

    if cmd == "truth":
        for c in truth(arg):
            print(f"{int(c['start'] // 60):3d}:{int(c['start'] % 60):02d}  {c['title']}")
    elif cmd == "score":
        gold = truth(url) if url else None
        print(json.dumps(score(json.loads(Path(arg).read_text()), gold), ensure_ascii=False, indent=1))
    elif cmd == "report":
        rows = []
        for f in sorted(Path(arg).glob("*.json")):
            u = f.with_suffix(".url")
            gold = None
            if u.is_file():
                try:
                    gold = truth(u.read_text().strip())
                except Exception as e:  # noqa: BLE001
                    print(f"{f.name}: fără etalon ({e})", file=sys.stderr)
            rows.append({"video": f.stem[:28], **score(json.loads(f.read_text()), gold)})
        if not rows:
            print("niciun .json în " + arg); return
        cols = ["video", "durata", "capitole", "capitole_autor", "F1@10s", "F1@30s", "abatere_s",
                "acoperit_%", "gauri_2min", "cadru_in_interval_%", "cifre_sustinute_%"]
        w = {c: max(len(c), *(len(str(r.get(c, "-"))) for r in rows)) for c in cols}
        print("  ".join(c.ljust(w[c]) for c in cols))
        for r in rows:
            print("  ".join(str(r.get(c, "-")).ljust(w[c]) for c in cols))
        for c in ("F1@10s", "acoperit_%", "cadru_in_interval_%", "cifre_sustinute_%"):
            vals = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
            if vals:
                print(f"media {c}: {statistics.mean(vals):.2f}")
    else:
        print(__doc__); sys.exit(2)


if __name__ == "__main__":
    main()
