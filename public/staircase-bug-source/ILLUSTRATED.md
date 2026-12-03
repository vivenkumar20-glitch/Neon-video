# The Staircase Bug: Illustrated Edition

A six-minute, 36-shot hand-authored 2D version of the same explainer. The illustrated edition replaces the persistent diagnostic panels with full-frame scene work, ink outlines, warm palette changes, close-ups, original character acting, and fewer on-screen labels. The animated cutaway diagrams are separate shots within the film.

- [Play the illustrated film](../staircase-bug-illustrated.mp4)
- [English captions](staircase-bug.vtt)
- [Narration and research](README.md)
- [Illustration and animation source](illustrated.py)

The visual reference was [TED-Ed's lesson directed by Anton Bogaty](https://www.youtube.com/watch?v=gePOX4nbMU4). No frames, characters, art, audio, or other media from that lesson were reused. The backgrounds, character shapes, pose changes, staircases, and linework in this film are functions in the source code. Neither editor-drawn binary assets nor AI-generated images are required.

## Rebuild

Follow the audio preparation steps in [README.md](README.md), then render and mux:

```sh
mkdir -p illustrated
seq 0 11 | xargs -P 4 -n 1 python illustrated.py
for n in $(seq -w 0 11); do printf "file '%s.mp4'\n" "$n"; done > illustrated/concat.txt
ffmpeg -f concat -safe 0 -i illustrated/concat.txt -i video/mix.m4a \
  -map 0:v -map 1:a -c:v copy -c:a aac -b:a 72k -movflags +faststart -t 360 staircase-bug-illustrated.mp4
```

Optional: run `python illustrated.py boards` to render storyboards for the three main shot beats of each chapter.
