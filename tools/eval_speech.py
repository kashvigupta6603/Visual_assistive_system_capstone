"""Speech-to-text evaluation on speech_dataset (30 clips, 10 per language).
Run from proj:  python tools/eval_speech.py --data <path to speech_dataset folder>
Needs SARVAM_API_KEY. Writes results/stt_eval.csv, results/stt_summary.csv,
results/figures/stt_cer.png. Modes compared: codemix (app default) and transcribe.
No keyterms are passed here (the app passes place names), so this is a plain-STT result.
"""
import argparse, csv, math, os, re, shutil, statistics, subprocess, time, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANG = {"Punjabi": "pa-IN", "Hindi": "hi-IN", "English": "en-IN"}
MODES = ["codemix", "transcribe"]


def norm(s):
    s = unicodedata.normalize("NFC", s or "").casefold()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    return lev(r, h) / max(len(r), 1)


def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    return lev(r, h) / max(len(r), 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit("ffmpeg not found. Run:  pip install imageio-ffmpeg   then rerun.")


def to_wav16(src, dst, exe):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src),
                        "-ac", "1", "-ar", "16000", str(dst)], capture_output=True)
    if r.returncode != 0 or not dst.exists():
        raise RuntimeError(r.stderr.decode(errors="ignore")[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    data = Path(a.data)
    key = os.environ.get("SARVAM_API_KEY")
    if not key:
        raise SystemExit("SARVAM_API_KEY not set in this terminal")
    from sarvamai import SarvamAI
    client = SarvamAI(api_subscription_key=key, timeout=20)
    exe = ffmpeg_exe()

    meta = list(csv.DictReader(open(data / "metadata" / "speech_dataset.csv", encoding="utf-8-sig")))
    print("clips:", len(meta))
    rows = []
    for m in meta:
        src = data / m["audio_path"]
        wav = data / "_wav16" / (m["utterance_id"] + ".wav")
        try:
            to_wav16(src, wav, exe)
        except Exception as e:
            print("convert failed", m["utterance_id"], e)
            continue
        for mode in MODES:
            hyp, err = "", ""
            t0 = time.perf_counter()
            try:
                with open(wav, "rb") as f:
                    r = client.speech_to_text.transcribe(
                        file=f, model="saaras:v4", mode=mode,
                        language_code=LANG[m["language"]],
                        request_options={"timeout_in_seconds": 20, "max_retries": 1})
                hyp = getattr(r, "transcript", "") or ""
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:100]}"
            ms = (time.perf_counter() - t0) * 1000
            rows.append(dict(id=m["utterance_id"], language=m["language"], mode=mode,
                             reference=m["transcript"], hypothesis=hyp,
                             cer=round(cer(m["transcript"], hyp), 4),
                             wer=round(wer(m["transcript"], hyp), 4),
                             exact=int(norm(m["transcript"]) == norm(hyp) and bool(hyp)),
                             ms=round(ms), error=err))
            print(f"{m['utterance_id']} {mode:10s} CER {rows[-1]['cer']:.2f}  {ms:5.0f} ms  {err}")

    R = ROOT / "results"
    (R / "figures").mkdir(parents=True, exist_ok=True)
    with open(R / "stt_eval.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summ = []
    print(f"\n{'language':9s} {'mode':10s} {'n':>3s} {'CER mean':>9s} {'CER med':>8s} {'WER mean':>9s} "
          f"{'exact':>6s} {'CI':>11s} {'ms p50':>7s} {'ms p95':>7s} {'fail':>4s}")
    for lang in list(LANG) + ["ALL"]:
        for mode in MODES:
            sel = [r for r in rows if (lang == "ALL" or r["language"] == lang) and r["mode"] == mode]
            if not sel:
                continue
            ok = [r for r in sel if not r["error"]]
            n = len(sel)
            ex = sum(r["exact"] for r in sel)
            lo, hi = wilson(ex, n)
            ms = sorted(r["ms"] for r in ok) or [0]
            line = [lang, mode, n, round(statistics.mean(r["cer"] for r in sel), 3),
                    round(statistics.median(r["cer"] for r in sel), 3),
                    round(statistics.mean(r["wer"] for r in sel), 3), ex,
                    f"{lo:.2f}-{hi:.2f}", ms[len(ms) // 2], ms[int(0.95 * (len(ms) - 1))],
                    n - len(ok)]
            summ.append(line)
            print(f"{line[0]:9s} {line[1]:10s} {line[2]:3d} {line[3]:9.3f} {line[4]:8.3f} {line[5]:9.3f} "
                  f"{line[6]:6d} {line[7]:>11s} {line[8]:7d} {line[9]:7d} {line[10]:4d}")
    with open(R / "stt_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["language", "mode", "n", "cer_mean", "cer_median", "wer_mean",
                    "exact_match", "exact_ci95", "ms_p50", "ms_p95", "failed"])
        w.writerows(summ)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    langs = list(LANG)
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.8))
    for k, mode in enumerate(MODES):
        cers = [next(s[3] for s in summ if s[0] == l and s[1] == mode) * 100 for l in langs]
        lat = [next(s[8] for s in summ if s[0] == l and s[1] == mode) for l in langs]
        xs = [i + (k - 0.5) * 0.35 for i in range(3)]
        axs[0].bar(xs, cers, 0.35, label=mode)
        axs[1].bar(xs, lat, 0.35, label=mode)
    for ax, t in zip(axs, ["Mean CER (%)", "Median latency (ms)"]):
        ax.set_xticks(range(3)); ax.set_xticklabels(langs, fontsize=8); ax.set_ylabel(t, fontsize=8)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(R / "figures" / "stt_cer.png", dpi=200)
    print("saved results/figures/stt_cer.png")


if __name__ == "__main__":
    main()