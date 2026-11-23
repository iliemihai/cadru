#!/usr/bin/env python3
"""Server local pentru Cadru (cadru.html).

Servește pagina pe http://127.0.0.1:8765 și face trei lucruri pe care browserul nu le poate face singur:
  * descarcă link-uri (YouTube etc.) cu yt-dlp, ca MP4 H.264 cu moov la început;
  * citește textul de pe cadre cu Apple Vision (cadru_ocr.swift, compilat o dată, local, gratis);
  * transcrie vorbirea cu motorul de vorbire din macOS 26 (cadru_asr.swift, pe Neural Engine, ~60× timp real);
  * trimite structura video-ului la Claude ca să aleagă capitolele, ideile și cadrele cheie
    (opțional: `pip install anthropic` și ANTHROPIC_API_KEY sau `ant auth login`).

    python3 cadru_server.py           # apoi se deschide http://127.0.0.1:8765
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HOST = "127.0.0.1"
PORT = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--port=")), 8765)
ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.mkdtemp(prefix="video_extract_"))
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

# H.264 (avc1) ca să meargă și parserul MP4 din pagină și WebCodecs; max 1080p ajunge pt. text de pe slide-uri.
FORMAT = ("bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/"
          "bv*[vcodec^=avc1][height<=1080]+ba/"
          "b[ext=mp4][vcodec^=avc1][height<=1080]/"
          "bv*[height<=1080]+ba/b")
VERSION = 5                      # pagina îl compară cu ce așteaptă, ca să ceară repornirea unui server vechi
STATIC = {"/index.html": "text/html; charset=utf-8"}
PAGE = "cadru.html"
PROG = re.compile(r"^PROG\s+([\d.]+)%?\s*(.*)$")

TOOLS_DIR = Path.home() / "Library" / "Caches" / "cadru"
OCR_SRC, ASR_SRC = ROOT / "cadru_ocr.swift", ROOT / "cadru_asr.swift"
TOOL_LOCK = threading.Lock()
ASR_MAX_BYTES = 16 << 30
ASR_JOBS: dict[str, dict] = {}
OCR_MAX_IMAGES, OCR_MAX_BYTES = 128, 64 << 20

CLAUDE_MODEL = "claude-opus-5-5"
KEY_FILES = [ROOT / "cadru_key.txt", Path.home() / ".config" / "cadru" / "api_key"]


def load_key() -> str:
    """Cheia Claude: din mediu, altfel dintr-un fișier, ca să nu depindă de cum ai pornit serverul."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "mediu"
    for f in KEY_FILES:
        try:
            k = f.read_text().strip().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if k.startswith("sk-ant-"):
            os.environ["ANTHROPIC_API_KEY"] = k
            return str(f)
    return ""
SELECT_MAX_BYTES, SELECT_MAX_IMAGES = 40 << 20, 24


def run_job(jid: str, url: str) -> None:
    job, out = JOBS[jid], WORK / jid
    out.mkdir()
    cmd = ["yt-dlp", "--no-playlist", "--newline", "--no-simulate", "--no-warnings",
           "-f", FORMAT, "--merge-output-format", "mp4",
           "--postprocessor-args", "ffmpeg:-movflags +faststart",
           "--print", "before_dl:TITLE %(title)s",
           "--progress-template", "download:PROG %(progress._percent_str)s %(progress._speed_str)s",
           "-o", str(out / "video.%(ext)s"), "--", url]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail, part = [], 0
        for line in p.stdout:
            line = line.strip()
            if line.startswith("TITLE "):
                job["title"] = line[6:]
            elif (m := PROG.match(line)):
                pct = float(m.group(1))
                if pct < job.get("_last", 0) - 50:      # a început al doilea flux (audio după video)
                    part += 1
                job["_last"] = pct
                job["pct"] = min(99.0, (part * 100 + pct) / 2)
                job["speed"] = m.group(2).strip()
            elif line:
                tail = (tail + [line])[-8:]
                if "Merger" in line or "ffmpeg" in line.lower():
                    job["stage"] = "unesc video + audio"
        p.wait()
        files = sorted(out.glob("video.*"), key=lambda f: f.stat().st_size, reverse=True)
        mp4 = next((f for f in files if f.suffix == ".mp4"), None)
        if p.returncode != 0 or not mp4:
            raise RuntimeError("\n".join(tail[-3:]) or f"yt-dlp a ieșit cu codul {p.returncode}")
        job.update(state="done", pct=100.0, path=str(mp4), size=mp4.stat().st_size)
    except Exception as e:  # noqa: BLE001 — orice eroare ajunge la utilizator
        job.update(state="error", error=str(e)[:600])


# ---------- text de pe cadre (Apple Vision) ----------
def tool_binary(src: Path) -> Path | None:
    """Compilează un utilitar Swift de lângă server o singură dată (și din nou doar dacă sursa s-a schimbat)."""
    exe = TOOLS_DIR / src.stem
    with TOOL_LOCK:
        if not src.is_file():
            return None
        if exe.is_file() and exe.stat().st_mtime >= src.stat().st_mtime:
            return exe
        if not shutil.which("swiftc"):
            return None
        TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        lib = ["-parse-as-library"] if "@main" in src.read_text() else []   # @main cere modul bibliotecă; scripturile simple nu
        r = subprocess.run(["swiftc", "-O", *lib, str(src), "-o", str(exe)], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print(f"{src.name}: compilarea a eșuat:\n" + r.stderr[-1500:], file=sys.stderr)
            return None
        return exe


def tool_possible(src: Path) -> bool:
    return src.is_file() and ((TOOLS_DIR / src.stem).is_file() or bool(shutil.which("swiftc")))


def run_ocr(blobs: list[bytes], level: str = "fast") -> list[list[dict]]:
    exe = tool_binary(OCR_SRC)
    if not exe:
        raise RuntimeError("OCR indisponibil: lipsește cadru_ocr.swift lângă server sau swiftc (xcode-select --install)")
    d = Path(tempfile.mkdtemp(prefix="ocr_", dir=WORK))
    try:
        for i, b in enumerate(blobs):
            (d / f"{i:03d}.jpg").write_bytes(b)
        r = subprocess.run([str(exe), str(d), level], capture_output=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError("OCR a eșuat: " + r.stderr.decode(errors="replace")[-300:])
        res = json.loads(r.stdout or b"{}")
        return [res.get(f"{i:03d}.jpg", []) for i in range(len(blobs))]
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------- transcriere (motorul de vorbire din macOS 26) ----------
def run_asr(aid: str, video: Path, lang: str, owned: bool) -> None:
    job = ASR_JOBS[aid]
    d = Path(tempfile.mkdtemp(prefix="asr_", dir=WORK))
    try:
        exe = tool_binary(ASR_SRC)
        if not exe:
            raise RuntimeError("transcrierea Apple nu e disponibilă (lipsește cadru_asr.swift sau swiftc)")
        audio = d / "audio.m4a"                              # doar pista audio, fără recodare (~1 s)
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-c:a", "copy", str(audio)], capture_output=True, timeout=300)
        if r.returncode != 0:                                # codec audio care nu încape în .m4a: recodăm la 16 kHz mono
            audio = d / "audio.wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(audio)], capture_output=True, timeout=900)
            if r.returncode != 0:
                raise RuntimeError("nu pot extrage sunetul: " + r.stderr.decode(errors="replace")[-200:])
        if owned:
            video.unlink(missing_ok=True)
        p = subprocess.Popen([str(exe), str(audio), lang], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        for line in p.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "text" in m:
                job["segments"].append({"t": m["t"], "end": m["end"], "text": m["text"]})
            elif "dur" in m:
                job["dur"] = m["dur"]
            elif "status" in m:
                job["status"] = m["status"]
            elif "error" in m:
                job.update(state="error", error=m["error"], code=m.get("code", "failed"))
        p.wait()
        if job["state"] != "error":
            if p.returncode != 0:
                job.update(state="error", error=(p.stderr.read() or f"cod {p.returncode}")[-300:], code="failed")
            else:
                job["state"] = "done"
    except Exception as e:  # noqa: BLE001
        job.update(state="error", error=str(e)[:400], code="failed")
    finally:
        if owned:
            video.unlink(missing_ok=True)
        shutil.rmtree(d, ignore_errors=True)


# ---------- Claude ----------
def claude_status() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(load_key() or (Path.home() / ".config" / "anthropic").is_dir())


def run_claude(req: dict) -> dict:
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("lipsește SDK-ul Claude: pip install anthropic") from None
    images, prompt, schema = req.get("images") or [], str(req.get("prompt") or ""), req.get("schema")
    if not prompt or not isinstance(schema, dict) or not isinstance(images, list) or len(images) > SELECT_MAX_IMAGES:
        raise ValueError("cerere invalidă")
    content = []
    for i, b64 in enumerate(images):                      # imaginile înaintea textului
        content.append({"type": "text", "text": f"Contact sheet {i + 1}/{len(images)}"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": str(b64)}})
    content.append({"type": "text", "text": prompt})
    t0 = time.time()
    try:
        client = anthropic.Anthropic()
        resp = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=str(req.get("system") or ""),
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.AuthenticationError:
        raise RuntimeError("cheia Claude e invalidă (ANTHROPIC_API_KEY)") from None
    except anthropic.RateLimitError:
        raise RuntimeError("limită de cereri Claude atinsă; încearcă peste un minut") from None
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Claude a răspuns {e.status_code}: {e.message}") from None
    except anthropic.APIConnectionError:
        raise RuntimeError("nu ajung la api.anthropic.com (internet?)") from None
    except anthropic.AnthropicError as e:               # de ex. nicio cheie configurată
        raise RuntimeError(f"Claude nu e configurat: {e}. Setează ANTHROPIC_API_KEY sau rulează `ant auth login`.") from None
    if resp.stop_reason == "refusal":
        raise RuntimeError("Claude a refuzat cererea")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("răspunsul lui Claude a fost tăiat (max_tokens)")
    text = next((b.text for b in resp.content if b.type == "text"), "")
    u = resp.usage
    return {"result": json.loads(text), "model": resp.model, "seconds": round(time.time() - t0, 1),
            "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # liniște în terminal, în afară de erori
        pass

    def _host_ok(self) -> bool:  # protecție DNS-rebinding: doar localhost
        return (self.headers.get("Host") or "").split(":")[0] in ("127.0.0.1", "localhost")

    def _json(self, code: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > limit:
            raise ValueError("corp lipsă sau prea mare")
        return self.rfile.read(n)

    def do_GET(self):
        if not self._host_ok():
            return self._json(403, {"error": "host"})
        path = urlparse(self.path).path
        if path == "/":
            path = "/index.html"
        if path in STATIC:
            return self._file(ROOT / PAGE, STATIC[path])
        if path == "/api/local" and "--dev" in sys.argv:        # doar pentru teste: servește un fișier local
            q = dict(x.split("=", 1) for x in (urlparse(self.path).query or "").split("&") if "=" in x)
            f = Path(unquote(q.get("f", "")))
            if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".m4v"):
                return self._file(f, "video/mp4")
            return self._json(404, {"error": "nu găsesc fișierul"})
        if path == "/api/health":
            return self._json(200, {"ok": True, "version": VERSION, "ytdlp": bool(shutil.which("yt-dlp")), "ffmpeg": bool(shutil.which("ffmpeg")),
                                    "ocr": tool_possible(OCR_SRC), "asr": tool_possible(ASR_SRC),
                                    "claude": claude_status()})
        if (m := re.fullmatch(r"/api/asr/([0-9a-f]{32})", path)):
            job = ASR_JOBS.get(m.group(1))
            if not job:
                return self._json(404, {"error": "transcriere inexistentă"})
            since = int(dict(x.split("=", 1) for x in (urlparse(self.path).query or "a=0").split("&") if "=" in x).get("since", 0) or 0)
            return self._json(200, {**{k: v for k, v in job.items() if k != "segments"}, "segments": job["segments"][since:]})
        if (m := re.fullmatch(r"/api/job/([0-9a-f]{32})", path)):
            job = JOBS.get(m.group(1))
            if not job:
                return self._json(404, {"error": "job inexistent"})
            return self._json(200, {k: v for k, v in job.items() if not k.startswith("_") and k != "path"})
        if (m := re.fullmatch(r"/api/file/([0-9a-f]{32})", path)):
            job = JOBS.get(m.group(1))
            if not job or job.get("state") != "done":
                return self._json(404, {"error": "fișierul nu e gata"})
            return self._file(Path(job["path"]), "video/mp4")
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._host_ok():
            return self._json(403, {"error": "host"})
        path = urlparse(self.path).path
        if path == "/api/fetch":
            return self._fetch()
        if path == "/api/ocr":
            return self._ocr()
        if path == "/api/select":
            return self._select()
        if path == "/api/asr":
            return self._asr()
        self._json(404, {"error": "not found"})

    def _fetch(self):
        try:
            url = str(json.loads(self._body(8192)).get("url", "")).strip()
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {"error": "cerere invalidă"})
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.netloc:
            return self._json(400, {"error": "dă un link http(s)"})
        if not shutil.which("yt-dlp"):
            return self._json(500, {"error": "yt-dlp lipsește: brew install yt-dlp ffmpeg"})
        jid = uuid.uuid4().hex
        with LOCK:
            JOBS[jid] = {"state": "running", "pct": 0.0, "title": "", "speed": "", "stage": "descarc"}
        threading.Thread(target=run_job, args=(jid, url), daemon=True).start()
        self._json(200, {"id": jid})

    def _ocr(self):
        # corp = JPEG-uri lipite unul după altul; X-Sizes spune lungimea fiecăruia
        try:
            sizes = [int(x) for x in (self.headers.get("X-Sizes") or "").split(",") if x]
            body = self._body(OCR_MAX_BYTES)
            if not sizes or len(sizes) > OCR_MAX_IMAGES or sum(sizes) != len(body) or min(sizes) <= 0:
                raise ValueError("X-Sizes nu se potrivește cu corpul")
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        blobs, p = [], 0
        for s in sizes:
            blobs.append(body[p:p + s])
            p += s
        try:
            level = "accurate" if "level=accurate" in (urlparse(self.path).query or "") else "fast"
            return self._json(200, {"lines": run_ocr(blobs, level)})
        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            return self._json(500, {"error": str(e)})

    def _asr(self):
        # ?lang=en-US&job=<id descărcare> (fișierul e deja pe server) sau corpul = fișierul video, citit în bucăți direct pe disc
        q = dict(x.split("=", 1) for x in (urlparse(self.path).query or "").split("&") if "=" in x)
        lang = q.get("lang", "en-US")
        if not re.fullmatch(r"[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8})*", lang):
            return self._json(400, {"error": "limbă invalidă"})
        if not shutil.which("ffmpeg"):
            return self._json(500, {"error": "lipsește ffmpeg: brew install ffmpeg", "code": "unavailable"})
        if (jid := q.get("job")):
            job = JOBS.get(jid) if re.fullmatch(r"[0-9a-f]{32}", jid) else None
            if not job or job.get("state") != "done":
                return self._json(404, {"error": "descărcarea nu există"})
            video, owned = Path(job["path"]), False
        else:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > ASR_MAX_BYTES:
                return self._json(400, {"error": "corp lipsă sau prea mare"})
            video, owned = WORK / f"in_{uuid.uuid4().hex}", True
            with video.open("wb") as f:
                while n > 0:
                    chunk = self.rfile.read(min(n, 4 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    n -= len(chunk)
        aid = uuid.uuid4().hex
        ASR_JOBS[aid] = {"state": "running", "dur": 0.0, "segments": [], "status": ""}
        threading.Thread(target=run_asr, args=(aid, video, lang, owned), daemon=True).start()
        self._json(200, {"id": aid})

    def _select(self):
        try:
            req = json.loads(self._body(SELECT_MAX_BYTES))
            return self._json(200, run_claude(req))
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "cerere invalidă"})
        except RuntimeError as e:
            return self._json(502, {"error": str(e)})

    def _file(self, p: Path, ctype: str) -> None:
        if not p.is_file():
            return self._json(404, {"error": "lipsește " + p.name})
        size = p.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with p.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)


def main() -> None:
    url = f"http://{HOST}:{PORT}/"
    try:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        if e.errno != 48:                                   # 48 = adresa e deja folosită (macOS)
            raise
        print(f"Portul {PORT} e ocupat: probabil Cadru rulează deja. Deschid {url}\n"
              f"Dacă nu e Cadru, vezi cine îl ține: lsof -nP -iTCP:{PORT} -sTCP:LISTEN")
        if "--no-open" not in sys.argv:
            webbrowser.open(url)
        return
    for src in (OCR_SRC, ASR_SRC):                               # compilăm utilitarele din timp
        threading.Thread(target=tool_binary, args=(src,), daemon=True).start()
    src = load_key()
    if claude_status():
        print(f"Cadru pornit: {url}  (fișiere temporare în {WORK})\n"
              f"✅ Claude: configurat (cheia din {src or 'profilul ant'}) — structura și slide-urile se scriu automat")
    else:
        print(f"Cadru pornit: {url}  (fișiere temporare în {WORK})\n"
              "⚠️  Claude: NECONFIGURAT — merge doar varianta locală, cu titluri slabe.\n"
              f"   Pune cheia în {KEY_FILES[0]} (un singur rând, sk-ant-...) și repornește.")
    print("Ctrl+C ca să oprești.")
    if "--no-open" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
