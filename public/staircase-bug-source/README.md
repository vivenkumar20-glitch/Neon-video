# The Staircase Bug

**A six-minute animated explainer** about why a character's shoe can clip through a stair even when its movement controller collides with that stair. All visuals are original geometry, paths, typography and animation rendered from code. No generated images, game footage or proprietary game assets were used. The spoken track uses an Indian English synthetic voice and an original procedural music and foley mix.

- [MP4 film](../staircase-bug.mp4)
- [English captions](staircase-bug.vtt)
- [Narration and chapter beats](story.json)

| Time | Chapter |
|---|---|
| 0:00 | The Staircase Bug |
| 0:30 | One Character, Two Shapes |
| 1:00 | Why Use a Capsule? |
| 1:30 | A Step Is Three Moves |
| 2:00 | Pose Meets Geometry |
| 2:30 | Ask the Floor |
| 3:00 | Solve the Leg Backward |
| 3:30 | Reach Has a Limit |
| 4:00 | The Footplant Window |
| 4:30 | What About Every Triangle? |
| 5:00 | Same Stairs, Better Plan |
| 5:30 | Stairs Are a Coordination Test |

## Technical references

- [Unity Manual: Character Controller component](https://docs.unity3d.com/6000.0/Documentation/Manual/class-CharacterController.html). Capsule size, properties and step offset.
- [Epic Games: IK setups](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-setups?application_version=4.27). Downward traces and two-bone IK for stair or uneven-ground placement.
- [Epic Games: Fix foot sliding with IK Retargeter](https://dev.epicgames.com/documentation/en-us/unreal-engine/fix-foot-sliding-with-ik-retargeter-in-unreal-engine). Contact information and planted goals.
- [Epic Games: Game Animation Sample](https://dev.epicgames.com/documentation/en-us/unreal-engine/game-animation-sample-project-in-unreal-engine). Public example of separate capsule movement and visual animation.

The staircase, capsule and limb simulation are teaching models. The film does not assert that Rockstar uses these exact algorithms or that they caused any particular GTA V frame.

## Build

Linux with Python 3, Pillow, NumPy, FFmpeg (including libx264), DejaVu fonts and, optionally, URW P052. Install edge-tts only if rebuilding speech and caption timestamps: it sends the narration text to the speech provider, not any images.

```sh
python -m pip install Pillow NumPy edge-tts
python narrate.py
python captions.py
python render.py
python mix.py
for n in $(seq -w 0 11); do printf "file '%s.mp4'\n" "$n"; done > video/concat.txt
ffmpeg -f concat -safe 0 -i video/concat.txt -i video/mix.m4a \
  -map 0:v -map 1:a -c copy -movflags +faststart -t 360 staircase-bug.mp4
```
