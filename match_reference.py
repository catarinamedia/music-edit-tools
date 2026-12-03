#!/usr/bin/env python3
"""match_reference - find out how a short version of a song was cut, and rebuild it.

Give it the full song and a reference clip of an official short edit (an anime TV-size
opening/ending, a radio edit, a trailer cut). It works out which parts of the full song the
clip uses and exactly where it jumps, then can render the same edit from your full-quality file.

    python3 match_reference.py song.mp3 tv_clip.mp4                 # print the edit map
    python3 match_reference.py song.mp3 tv_clip.mp4 -o tv_edit.wav  # also rebuild it
    python3 match_reference.py song.mp3 tv_clip.mp4 -o tv_edit.wav --play-out
        # after the clip's last segment, keep playing the full song to its natural end

The clip can be video (any format ffmpeg reads) and can include a different mix, a little
dialogue or a fade: matching uses harmony and timbre, not the raw waveform.
"""
import argparse, subprocess, tempfile, os, sys
import numpy as np, librosa, soundfile as sf

SR, HOP = 22050, 512

def load_any(path, sr):
    if path.lower().endswith(('.wav', '.flac', '.mp3', '.ogg', '.m4a', '.aac')):
        y, _ = librosa.load(path, sr=sr, mono=True); return y
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, 'a.wav')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(sr), w], check=True)
        y, _ = librosa.load(w, sr=sr, mono=True); return y

def features(y):
    c = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    m = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=20)[1:]
    z = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)
    X = np.vstack([z(c), 0.6 * z(m)])
    return X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)

def offsets(ref, song, win=1.5, step=0.5):
    """For each window of the clip, the best matching position in the song (vectorised diagonal sums)."""
    A, B = features(ref), features(song); fps = SR / HOP
    W, st = int(win * fps), max(1, int(step * fps))
    S = A.T @ B; nB = B.shape[1] - W
    rows = []
    for i in range(0, A.shape[1] - W, st):
        acc = np.zeros(nB)
        for k in range(W): acc += S[i + k, k:k + nB]
        j = int(np.argmax(acc)); rows.append((i / fps, j / fps - i / fps, acc[j] / W))
    return rows   # (clip time, offset = song time - clip time, match)

def segments(rows, tol=0.12, min_match=0.6):
    segs = []
    for t, off, s in rows:
        if s < min_match: continue
        if segs and abs(off - segs[-1]['off']) < tol:
            g = segs[-1]; g['t1'] = t; g['offs'].append(off)
        else:
            segs.append({'t0': t, 't1': t, 'off': off, 'offs': [off]})
    for g in segs: g['off'] = float(np.median(g['offs']))
    return [g for g in segs if g['t1'] - g['t0'] >= 1.0]

def find_switch(ref, song, t_from, t_to, off_a, off_b):
    """Moment between t_from and t_to where the clip stops following off_a and starts following off_b."""
    hop = 256
    mel = lambda y: librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=hop, n_mels=64))
    a0, a1 = int(t_from * SR), int(t_to * SR)
    R = mel(ref[a0:a1]); MA = mel(song[int((t_from + off_a) * SR):int((t_to + off_a) * SR)]); MB = mel(song[int((t_from + off_b) * SR):int((t_to + off_b) * SR)])
    n = min(R.shape[1], MA.shape[1], MB.shape[1]); W = 4
    def c(x, y): x = x - x.mean(); y = y - y.mean(); return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9)
    d = np.array([c(R[:, k:k + W].ravel(), MA[:, k:k + W].ravel()) - c(R[:, k:k + W].ravel(), MB[:, k:k + W].ravel()) for k in range(0, n - W, W)])
    # best split: maximise agreement with A before and B after
    sc = [d[:k].sum() - d[k:].sum() for k in range(1, len(d))]
    k = int(np.argmax(sc)) + 1
    return t_from + k * W * hop / SR

def snap_to_onset(song_full, sr, t, w=0.06):
    m = song_full.mean(1) if song_full.ndim > 1 else song_full
    a, b = int((t - w) * sr), int((t + w) * sr)
    o = librosa.onset.onset_strength(y=m[a:b].astype(np.float32), sr=sr, hop_length=32)
    return t - w + np.argmax(o) * 32 / sr if len(o) else t

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('song'); ap.add_argument('reference')
    ap.add_argument('-o', '--output', help='render the matched edit from the full song')
    ap.add_argument('--play-out', action='store_true', help="after the clip's last segment, play the full song to its end")
    ap.add_argument('--xfade', type=float, default=0.02, help='crossfade at each jump, seconds (default 0.02)')
    a = ap.parse_args()
    song = load_any(a.song, SR); ref = load_any(a.reference, SR)
    fmt = lambda s: f"{int(s // 60)}:{s % 60:05.2f}"
    rows = offsets(ref, song); segs = segments(rows)
    if not segs: sys.exit('Could not match the clip to the song.')
    jumps = []
    for g, h in zip(segs, segs[1:]):
        t = find_switch(ref, song, g['t1'], h['t0'] + 1.5, g['off'], h['off'])
        jumps.append(t)
    print(f"clip {fmt(len(ref) / SR)}, song {fmt(len(song) / SR)}; {len(segs)} segment(s):")
    starts = [segs[0]['t0']] + jumps; ends = jumps + [segs[-1]['t1'] + 1.5]
    for g, s, e in zip(segs, starts, ends):
        print(f"  clip {fmt(s)}-{fmt(e)}  =  song {fmt(s + g['off'])}-{fmt(e + g['off'])}")
    for g, h, t in zip(segs, segs[1:], jumps):
        sk = h['off'] - g['off']
        print(f"  jump at clip {fmt(t)}: song {fmt(t + g['off'])} -> {fmt(t + h['off'])} ({'skips' if sk > 0 else 'back'} {abs(sk):.2f} s)")
    if not a.output: return
    full, sr = sf.read(a.song) if a.song.lower().endswith(('.wav', '.flac')) else librosa.load(a.song, sr=44100, mono=False)
    if full.ndim > 1 and full.shape[0] < full.shape[1]: full = full.T
    # source spans in the full-quality song; snap each jump to the nearest attack on both sides
    spans = []
    for idx, g in enumerate(segs):
        s0 = (starts[idx] + g['off']) if idx else max(0.0, starts[0] + g['off'])
        s1 = (ends[idx] + g['off']) if idx < len(segs) - 1 else (len(full) / sr if a.play_out else ends[idx] + g['off'])
        spans.append([s0, s1])
    for k in range(len(spans) - 1):
        spans[k][1] = snap_to_onset(full, sr, spans[k][1]) - 0.015
        spans[k + 1][0] = snap_to_onset(full, sr, spans[k + 1][0]) - 0.015
    xf = int(a.xfade * sr); h = xf // 2
    tc = np.linspace(0, np.pi / 2, xf); tc = tc[:, None] if full.ndim > 1 else tc
    out = full[int(spans[0][0] * sr):int(spans[0][1] * sr)].copy()
    for k in range(1, len(spans)):
        pe = int(spans[k - 1][1] * sr); s = int(spans[k][0] * sr); e = int(spans[k][1] * sr)
        out = np.concatenate([out[:len(out) - h], full[pe - h:pe - h + xf] * np.cos(tc) + full[s - h:s - h + xf] * np.sin(tc), full[s - h + xf:e]])
    sf.write(a.output, out, sr, subtype='PCM_16')
    print(f"wrote {a.output} ({fmt(len(out) / sr)})")

if __name__ == '__main__':
    main()
