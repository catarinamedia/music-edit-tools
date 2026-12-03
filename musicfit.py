#!/usr/bin/env python3
"""musicfit - shorten or extend a song to an exact duration by re-splicing its own bars.

    python3 musicfit.py song.mp3 --duration 90 -o song_90s.wav
    python3 musicfit.py song.mp3 --duration 360 -o song_6min.wav    # extend
    python3 musicfit.py song.mp3 --duration 90 --report              # print the edit plan only

How it works: tracks beats and bars, describes every beat by its harmony and timbre,
finds places where the song repeats itself, and searches (dynamic programming) for the
path from the first beat to the last that hits the target length with the fewest,
least audible jumps. Jumps only land on the same beat of the bar, and each join is
sample-aligned and crossfaded. The song keeps its real intro and its real ending.
"""
import argparse, sys
import numpy as np, librosa, soundfile as sf

def analyse(y, sr, bpm_hint=None):
    hop = 256
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    cands = []
    for start in ([bpm_hint] if bpm_hint else [80, 100, 125, 150]):
        t, b = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, start_bpm=start, tightness=300)
        cands.append((float(np.atleast_1d(t)[0]), b))
    # pick the tempo whose beats line up best with onsets (normalised by beat count)
    def score(b): return oenv[b].mean()
    tempo, beats = max(cands, key=lambda c: score(c[1]) * (1 if 70 <= c[0] <= 170 else 0.7))
    bt = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    # downbeat phase: strongest low-frequency onsets
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[f < 150]), sr=sr, hop_length=hop)
    phase = int(np.argmax([low[beats[p::4]].mean() for p in range(4)]))
    # per-beat features
    fb = librosa.time_to_frames(bt, sr=sr, hop_length=512)
    ch = librosa.util.sync(librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512), fb)
    mf = librosa.util.sync(librosa.feature.mfcc(y=y, sr=sr, hop_length=512, n_mfcc=20)[1:], fb)
    rms = librosa.util.sync(librosa.feature.rms(y=y, hop_length=512), fb)
    z = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    F = np.vstack([z(ch), 0.7 * z(mf), 0.5 * z(rms)])
    F = F[:, :len(bt)]
    F = F / (np.linalg.norm(F, axis=0, keepdims=True) + 1e-9)
    return tempo, bt, phase, F

def jump_table(F, bt, phase, ctx=8, min_gap=8, top_k=40, min_sim=0.5):
    """For each beat i: candidate jumps 'play beat i-1, then continue from beat j'."""
    n = F.shape[1]; S = F.T @ F
    jumps = [[] for _ in range(n)]
    for i in range(ctx, n - ctx):
        cand = []
        for j in range(ctx, n - ctx):
            if abs(j - i) < min_gap or (j - i) % 4: continue          # same beat of the bar
            pre = np.mean([S[i - k, j - k] for k in range(1, ctx + 1)])
            post = np.mean([S[i + k, j + k] for k in range(0, ctx)])
            s = 0.5 * pre + 0.5 * post
            if s >= min_sim: cand.append((s, j))
        best = {}
        for sc, j in cand:                      # best jump per distance, so many lengths are reachable
            d = j - i
            if d not in best or sc > best[d][0]: best[d] = (sc, j)
        jumps[i] = sorted(best.values(), reverse=True)[:top_k]
    return jumps

EXACT = 0.25
def plan(bt, total_len, jumps, target, jump_penalty=0.35, min_run=16):
    """DP over (beat, beats played) -> cheapest path from beat 0 to the last beat.
    Lengths are counted in beats; the tail after the last beat is added at render."""
    n = len(bt); dur = np.diff(np.append(bt, total_len))
    beat_len = np.median(np.diff(bt))
    tail = total_len - bt[-1]
    T = int(round((target - bt[0] - tail) / beat_len)) + 1    # beats to play
    T = max(T, 8) + 40
    INF = 1e18
    # state: cost[t][i][r] with r = beats since last jump (capped at min_run)
    R = min_run + 1
    cost = np.full((T, n, R), INF); back = {}
    for s0 in range(0, min(17, n), 4):
        cost[0, s0, R - 1] = 0.12 * (s0 // 4)       # small cost per intro bar trimmed
    for t in range(T - 1):
        layer = cost[t]
        alive = np.argwhere(layer < INF)
        for i, r in alive:
            c = layer[i, r]
            # continue normally
            if i + 1 < n:
                nr = min(r + 1, R - 1)
                if c < cost[t + 1, i + 1, nr]:
                    cost[t + 1, i + 1, nr] = c; back[(t + 1, i + 1, nr)] = (i, r, None)
            # jump: play beat i, then go to beat j (j's predecessor is replaced by i)
            if r == R - 1 and i + 1 < n:
                for s, j in jumps[i + 1]:
                    nc = c + jump_penalty + (1 - s)
                    if nc < cost[t + 1, j, 0]:
                        cost[t + 1, j, 0] = nc; back[(t + 1, j, 0)] = (i, r, (i + 1, j))
    end = n - 1
    best = None
    T0 = T - 40
    for tt in range(max(1, T0 - 40), T):          # nearest feasible length, trading off join quality
        r = int(np.argmin(cost[tt, end])); c = cost[tt, end, r]
        if c < INF:
            dts = abs(T0 - 1 - tt) * beat_len
            sc = c + 0.01 * dts + (0 if dts <= 0.03 * target else 3 + 50 * (dts / target - 0.03))
            if best is None or sc < best[0]: best = (sc, tt, r)
    if best is None: sys.exit("No path found - try a target closer to the original length or lower --min-sim.")
    _, t, r = best; i = end; cuts = []
    while t > 0:
        pi, pr, jmp = back[(t, i, r)]
        if jmp: cuts.append(jmp)
        t, i, r = t - 1, pi, pr
    return i, cuts[::-1]

def render(y, sr, bt, cuts, out_path, start=0, xfade=0.025):
    mono = y.mean(1) if y.ndim > 1 else y
    oenv = librosa.onset.onset_strength(y=mono.astype(np.float32), sr=sr, hop_length=64)
    ot = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=64)
    def hit(t, w=0.04):
        k = (ot > t - w) & (ot < t + w); return ot[k][np.argmax(oenv[k])] if k.any() else t
    def align(ta, tb, win=0.12, s=0.008):
        A, B, w = int(ta * sr), int(tb * sr), int(win * sr); r = mono[A:A + w]; best = (-9, 0)
        for d in range(-int(s * sr), int(s * sr) + 1, 2):
            g = mono[B + d:B + d + w]
            if len(g) < w: continue
            c = np.dot(r, g) / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-9)
            if c > best[0]: best = (c, d)
        return tb + best[1] / sr
    pre = 0.012; xf = int(xfade * sr); h = xf // 2
    tc = np.linspace(0, np.pi / 2, xf); tc = tc[:, None] if y.ndim > 1 else tc
    cur = 0 if start == 0 else max(0, int((hit(bt[start]) - 0.03) * sr))
    segs = []
    for a, b in cuts:
        ta = hit(bt[a]); tb = align(ta, hit(bt[b]))
        segs.append((cur, int((ta - pre) * sr))); cur = int((tb - pre) * sr)
    segs.append((cur, len(y)))
    out = y[segs[0][0]:segs[0][1]].copy()
    for k in range(1, len(segs)):
        pe = segs[k - 1][1]; s, e = segs[k]
        out = np.concatenate([out[:len(out) - h], y[pe - h:pe - h + xf] * np.cos(tc) + y[s - h:s - h + xf] * np.sin(tc), y[s - h + xf:e]])
    if start:
        fi = int(min(1.0, 2 * np.median(np.diff(bt))) * sr); ramp = np.linspace(0, 1, fi) ** 2
        out[:fi] *= ramp[:, None] if out.ndim > 1 else ramp
    # trim trailing silence
    m = np.abs(out.mean(1) if out.ndim > 1 else out); nz = np.where(m > 10 ** (-60 / 20))[0]
    out = out[:nz[-1] + int(0.3 * sr)] if len(nz) else out
    sf.write(out_path, out, sr, subtype='PCM_16')
    return len(out) / sr

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input'); ap.add_argument('--duration', type=float, required=True, help='target length in seconds')
    ap.add_argument('-o', '--output'); ap.add_argument('--bpm', type=float, help='tempo hint if detection is off')
    ap.add_argument('--min-sim', type=float, default=0.5, help='lower = more possible cut points, riskier joins')
    ap.add_argument('--report', action='store_true', help='print the edit plan without rendering')
    ap.add_argument('--no-stretch', action='store_true', help='never adjust tempo; output lands on the nearest clean edit')
    ap.add_argument('--max-stretch', type=float, default=0.04, help='largest tempo change allowed to hit the exact length (default 0.04 = 4%%)')
    a = ap.parse_args()
    y, sr = sf.read(a.input) if a.input.lower().endswith(('.wav', '.flac')) else librosa.load(a.input, sr=44100, mono=False)
    if y.ndim > 1 and y.shape[0] in (1, 2) and y.shape[0] < y.shape[1]: y = y.T
    mono = (y.mean(1) if y.ndim > 1 else y).astype(np.float32)
    y22 = librosa.resample(mono, orig_sr=sr, target_sr=22050)
    tempo, bt, phase, F = analyse(y22, 22050, a.bpm)
    env = librosa.feature.rms(y=mono, hop_length=512)[0]; loud = np.where(20*np.log10(env+1e-9) > 20*np.log10(env.max()) - 50)[0]
    total = (loud[-1] * 512) / sr if len(loud) else len(mono) / sr   # end of audible music, not file end
    print(f"tempo ~{tempo:.1f} BPM, {len(bt)} beats, length {total:.1f}s -> target {a.duration:.1f}s")
    jumps = jump_table(F, bt, phase, min_sim=a.min_sim)
    start, cuts = plan(bt, total, jumps, a.duration)
    fmt = lambda s: (lambda r: f"{int(r // 60)}:{r % 60:05.2f}")(round(s, 2))
    for x, (i, j) in enumerate(cuts, 1):
        print(f"  cut {x}: at {fmt(bt[i])} jump to {fmt(bt[j])} ({'back' if j < i else 'ahead'} {abs(bt[j] - bt[i]):.1f}s)")
    if a.report: return
    out = a.output or a.input.rsplit('.', 1)[0] + f"_{int(a.duration)}s.wav"
    L = render(y, sr, bt, cuts, out, start=start)
    if start: print(f"  intro trimmed: starts at {fmt(bt[start])}")
    ratio = L / a.duration
    if not a.no_stretch and abs(L - a.duration) > 0.02:
        if abs(ratio - 1) <= a.max_stretch:
            import subprocess, os
            tmp = out + '.tmp.wav'; os.replace(out, tmp)
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-af',
                            f'rubberband=tempo={ratio:.6f}:transients=crisp:pitchq=quality:channels=together', out], check=True)
            os.remove(tmp)
            print(f"  tempo adjusted {100 * (ratio - 1):+.1f}% to land exactly on {fmt(a.duration)}")
            L = sf.info(out).duration
        else:
            print(f"  note: nearest clean edit is {fmt(L)}; exact fit would need a {100 * (ratio - 1):+.1f}% tempo change (limit {100 * a.max_stretch:.0f}%), left as is")
    print(f"wrote {out} ({fmt(L)})")

if __name__ == '__main__':
    main()
