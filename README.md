# music-edit-tools

Command-line tools for editing songs to length: shorten or extend a track to an exact duration, copy how an official short version (anime TV-size, radio edit) was cut, and work with instrument stems.

Made by [Catarina Fidalgo](https://github.com/catarinamedia) while building a TV-size (≈1:30) edit of an anime ending theme.

## Tools

| Tool | What it does |
|---|---|
| `match_reference.py` | Give it the full song and a clip of an official short version. It finds which parts of the song the clip uses and exactly where it jumps, and can rebuild that edit from your full-quality file. |
| `musicfit.py` | Shortens or extends a song to a target duration by re-splicing its own bars. Keeps the real intro and ending, cuts only where the song repeats itself, and lands on the exact second with at most a 4% pitch-preserving tempo change. |

Looping and stem separation use existing open-source tools; see [Other tools](#other-tools).

## Install

Needs Python 3.10+ and [ffmpeg](https://ffmpeg.org/) built with the `rubberband` filter (check with `ffmpeg -filters | grep rubberband`).

```bash
pip install -r requirements.txt
```

## match_reference.py: copy an official short edit

```bash
python3 match_reference.py song.mp3 tv_clip.mp4                       # print the edit map
python3 match_reference.py song.mp3 tv_clip.mp4 -o tv_edit.wav --play-out
```

The clip can be a video and can have a different mix or a fade: matching uses harmony and timbre, not the raw waveform. Example output:

```
clip 0:39.22, song 4:30.81; 2 segment(s):
  clip 0:00.00-0:26.82  =  song 3:15.84-3:42.66
  clip 0:26.82-0:39.05  =  song 4:11.45-4:23.68
  jump at clip 0:26.82: song 3:42.66 -> 4:11.45 (skips 28.79 s)
```

`--play-out` keeps playing the full song after the clip's last segment, so the edit ends on the song's natural ending even if the clip was cut short. Each jump is snapped to the nearest attack on both sides and joined with a 20 ms crossfade (`--xfade` to change).

## musicfit.py: fit a song to a duration

```bash
python3 musicfit.py song.mp3 --duration 90 -o song_90s.wav      # shorten to 1:30
python3 musicfit.py song.mp3 --duration 360 -o song_6min.wav    # extend to 6:00
python3 musicfit.py song.mp3 --duration 90 --report             # show the planned cuts only
python3 musicfit.py song.mp3 --duration 90 --no-stretch         # never change tempo
```

How it works: tracks beats and bars, describes every beat by harmony and timbre, finds where the song repeats itself, and searches (dynamic programming) for the path from the start to the real ending that hits the target with the fewest, least audible jumps. Jumps land on the same beat of the bar and are sample-aligned and crossfaded.

**Known limits.** It does not yet know where the vocals are, so an automatic plan can cut through a word. Check the cuts (`--report`) before using the result. Pop songs are built in 8-bar blocks, so clean cut points are often ~15 s apart; exact lengths come from trimming whole intro bars plus the small tempo change.

## Lessons for a good TV-size edit

- If an official short version exists, copy it (`match_reference.py`). Hand-tuned crossfades never sounded as natural as the real edit.
- Never cut where someone is singing. Singers often carry a word over the downbeat and breathe just after it, so mid-chorus joins belong in that breath.
- Jump by whole bars, ideally whole phrases (4 or 8 bars), landing on the same beat of the bar.
- Let the last sung line finish before moving to the ending.

## Other tools

- **Looping / extend by looping:** [PyMusicLooper](https://github.com/arkrow/PyMusicLooper): `pymusiclooper extend --path song.wav --extended-length 600`
- **Stems:** [Demucs](https://github.com/facebookresearch/demucs) (`htdemucs_6s`: vocals, drums, bass, guitar, piano, other) and [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (RoFormer models, woodwinds, drum-kit split, karaoke). A synth or lead instrument usually lands in "other" together with the pads.

## Roadmap

- Vocal-aware cutting in `musicfit.py` (use the vocal stem to forbid cuts on singing)
- Structure-aware presets (intro → verse → pre-chorus → chorus → ending)
- Stem-level joins: put a vocal line over a matching instrumental passage to remove a cut entirely

## License

MIT
