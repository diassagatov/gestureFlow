# Add-on: Open-Palm Swipes

GestureFlow's core is four static gestures. This add-on adds a second, more natural way to change slides:
**show an open palm and move it quickly left or right**, like turning a page.

| Movement (as you see yourself in the preview) | Command | Key |
|---|---|---|
| ✋ open palm moves **to the left** | Next | → |
| ✋ open palm moves **to the right** | Previous | ← |

The static gestures keep working at the same time: ☝️ Next, ✌️ Previous, 👌 Start, 🤘 End.

## How to use

1. Start the app as usual (`run.bat`, or `run.bat dry` to rehearse without sending keys).
2. Raise your hand with all four fingers extended, palm towards the camera.
3. Move it sideways by roughly a forearm's length (about 1/5 of the camera picture) in a quick stroke, under 0.6 s.
4. Bring the hand back **slowly**, or close it / drop it before moving it back.

In the preview window a yellow bar labelled *palm: swipe* appears as soon as an open palm is tracked.
It grows towards the side you move to. When it reaches the end, the command fires and the window shows
`FIRED: Next (swipe)`. Every swipe is logged in `reports/live_log.csv` as `swipe_left` / `swipe_right`.

## How it works

```mermaid
flowchart LR
  F[Frame] --> MP[MediaPipe<br/>21 landmarks]
  MP --> C[LightGBM<br/>static gestures] --> FSM[Trigger FSM]
  MP --> P{Open palm?<br/>finger geometry}
  P -- yes --> T[Track palm centre<br/>last 0.6 s]
  T --> S{Moved >= 18% of width<br/>mostly horizontal?}
  S -- yes --> K[Next / Previous]
  FSM --> K2[Next / Previous / Start / End]
  K -. blocks 1 s .-> FSM
  K2 -. blocks 1 s .-> T
```

The add-on uses the same MediaPipe landmarks as the rest of the app and needs **no new model**:

1. **Open-palm test.** The finger-state logic of the rule baseline (`models/rules.py`, `finger_states`) checks
   that the index, middle, ring and little fingers are straight (joint angle above 140°) and reach away from
   the wrist. The thumb is ignored, so a palm with the thumb tucked in also counts.
2. **Palm centre.** The mean of the wrist and the four knuckles. These points stay put when the fingers wiggle,
   so the track is smooth. The position is measured in units of the frame width, which makes the threshold
   independent of the camera resolution.
3. **Stroke detection.** The detector keeps the palm positions of the last `max_duration` (0.6 s). It compares the
   current position with the right-most and left-most points of that window. A swipe fires when the palm has
   moved at least `min_distance` (18 % of the frame width) and the vertical movement is at most
   `max_vertical_ratio` (0.6) of the horizontal one. Raising or lowering the hand is not a swipe.
4. **Track breaks.** If the open palm is lost for more than 0.15 s, the track starts again, so two separate small
   movements cannot add up to one swipe.
5. **Cooldown and coordination with the FSM.** After a swipe nothing fires for 1 s, which swallows the hand moving
   back. Swipes and static gestures block each other: after a ☝️ Next no swipe can fire for 1 s, and after a swipe
   no static gesture can fire for 1 s. So one movement can never produce two slide changes.
6. **Direction.** The app mirrors the camera image like a mirror, so "left" is your left. If `mirror_preview` is
   turned off in `config.yaml`, the detector flips the direction itself, so the meaning stays the same.

Code: `src/gestureflow/swipe.py` (detector, about 120 lines), wired in `pipeline.py` (`GesturePipeline.process`)
and `app.py` (key sending, preview bar).

### Why the open-palm check is reliable

On the HaGRID test hands (the same data as the main study), the open-palm test gave these results:

| HaGRID gesture | Recognised as open palm |
|---|---|
| `palm`, `stop`, `four` (open hand) | **100 %** |
| `one`, `peace`, `rock` (our commands) | **0 %** |
| `ok` | 1.1 % |
| other non-open poses | 4.8 % |
| `no_gesture` (relaxed hand) | 55 % |

The open palm therefore never collides with the four command gestures. A relaxed hand is often half open,
which is why a palm alone does nothing: it must also make a fast, wide, horizontal stroke.

## Settings (`config.yaml`)

```yaml
swipe:
  enabled: true             # false turns the add-on off
  min_distance: 0.18        # how far the palm must travel (share of frame width)
  max_duration: 0.6         # within how many seconds
  max_vertical_ratio: 0.6   # how straight the stroke must be
  cooldown_seconds: 1.0     # pause after a swipe
  left: one                 # palm to the left  -> command of gesture 'one'   (Next)
  right: peace              # palm to the right -> command of gesture 'peace' (Previous)
```

* Swipes fire by accident while you talk → raise `min_distance` (0.25) or lower `max_duration` (0.45).
* Swipes are hard to trigger → lower `min_distance` (0.14).
* Opposite direction preferred ("move the hand towards the next slide") → swap `left` and `right`.

## Tests

`tests/test_swipe.py` has 22 automated tests:

* the open-palm test on reference poses: true only for the palm, false for ☝️ ✌️ 👌 🤘 and a fist;
* fast left and right strokes fire once, with the right command;
* a slow drift, a palm held still, a mostly vertical move, a too-short move, or a moving non-palm hand do not fire;
* the return stroke within the cooldown is ignored, and a second swipe after it works;
* losing the palm in the middle restarts the track;
* full pipeline: a swipe sends Next, the direction flips without mirroring, static gestures still work with
  swipes on, a swipe right after ☝️ is blocked, and swipes can be disabled.

## Limitations

* A **fast** return stroke that starts after the 1 s cooldown counts as a swipe in the other direction. Bring the
  hand back slowly, or close/lower it first.
* Very fast strokes can blur the hand so MediaPipe loses it for a few frames. Gaps up to 0.15 s are tolerated;
  longer losses cancel the swipe (a miss, never a wrong command).
* The thresholds were chosen from the geometry of the movement and checked with synthetic tests. Unlike the
  static gestures, swipes were not part of the live 120-prompt study.
