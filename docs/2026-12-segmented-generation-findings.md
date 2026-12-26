# Segmented generation: findings and experiments (December 2026)

Status as of 2026-12-26. Covers the split-video batch setup
(`scripts/run_batch.sh`): videos split into segments of at most 49 generated
frames, one Qwen3-VL prompt per segment, and segments chained by carrying the
last `CONTEXT_FRAMES` generated frames into the next segment as known frames.

Evidence comes from batch `regen-16-12` (3 videos, recorded 2026-12-05, StructHuman,
14B VACE + LoRA step-4249, 24 fps, stride 1, 44 new + 5 carried frames per segment).

---

## 1. Visual artefacts build up along the segment chain (open, main problem)

### Observation

Human regions degrade from segment to segment. Bottom-left of video 001, one
frame from the middle of each segment, s000–s011:

![bottom-left region over segments s000–s011](img/2026-12-artefacts/bl_segs.png)

- s000: clean, realistic.
- s002–s004: clothing gets glossy, bluer and over-sharpened.
- s006 onwards: a psychedelic blue/green/camouflage texture that then stays
  frozen across the following segments.

The background stays correct the whole time.

Source | output | conditioning, frame 440 (segment s010):

![source vs output vs conditioning, frame 440](img/2026-12-artefacts/cmp440.png)

### Cause

There is a feedback loop in the carry-over design:

- **Background:** every segment rebuilds it from the real pixels in the
  StructHuman conditioning, so it stays anchored to the source.
- **Human regions:** the conditioning shows only a gray fill plus a skeleton.
  The only appearance information a segment gets is the carried-over frames,
  which are the *previous segment's output*. Each segment re-encodes that output
  through the VAE and regenerates it, so small errors (contrast, sharpening,
  colour bias) are amplified on every pass. Nothing pulls the texture back to
  ground truth.
- The reference image (first overlay frame) is itself gray blobs, so it gives no
  appearance anchor either.

Conditions that make it worse, all present in the bad region:

- **Static people** (seated passengers): the model mostly copies the carried
  frames instead of generating fresh content.
- **Large merged masks:** several people fuse into one gray blob.
- **Broken pose:** in that region DWPose produced one giant crossed skeleton
  spanning two people, and none at all for a third (see the conditioning crops
  below). Without structure, the model leans even more on the carried frames.

![conditioning, bottom-left over segments](img/2026-12-artefacts/bl_segs_c.png)

### Ruled out

- **Global colour drift:** output-to-source saturation stays flat at about
  1.10–1.21× over all 34 segments. The colour-anchor corrections logged per
  segment are small and stable (b shift about +5 to +7, std scale about
  0.8–1.1). The anchor works for colour statistics, but it cannot fix texture.
- **Position within a segment:** saturation is identical at every frame position
  (about 1.13–1.14×). The degradation happens between segments, not within one.
- **Context blur at its current setting:** sigma 1 px is far too weak against a
  pattern this coarse.

### Existing countermeasures (`regenhuman/carryover.py`)

| Measure | Effect | Limitation |
|---|---|---|
| Lossless PNG tail | no H.264 loss in carried frames | the generation errors themselves still carry over |
| Colour anchor (LAB mean/std from segment 0) | stops colour/saturation drift | statistics only, not texture |
| Context softening (`CONTEXT_BLUR`) | low-pass on carried human regions | 1 px does nothing against coarse patterns |
| VACE mask alignment fix | carried latents correctly marked as known | needed for correctness; no effect on drift |

---

## 2. Experiments for the artefact problem

All three run on video 001 of `regen-16-12`, reusing its segments and prompts, so
only the carry-over setting differs. The damage is clear by s006–s008, so about 10
segments per run is enough. Compare `runs/exp_*/work/001_*/s00{0..9}/output.mp4`
against s000 and against each other.

| Exp | Setting | Question it answers | Expected |
|---|---|---|---|
| A | `CONTEXT_FRAMES=0` | Is the chain the cause? | every segment as clean as s000, but identity/appearance jumps at every boundary |
| B | `CONTEXT_RESET=3` | Does bounding the chain length keep quality? | quality bounded to s000–s002 level, with a jump every 3 segments |
| C | `CONTEXT_BLUR=4` | Can stronger softening break the loop and keep the chain? | less high-frequency texture; colour blotches may still compound |

`CONTEXT_RESET=N` (new in `run_batch.sh`, default 0 = off): every N-th segment
starts without carried frames and with a new colour anchor.

```bash
for exp in "A CONTEXT_FRAMES=0" "B CONTEXT_RESET=3" "C CONTEXT_BLUR=4"; do
  set -- $exp; D=runs/exp_$1
  mkdir -p $D && head -1 runs/16-12-batch/manifest.txt > $D/manifest.txt
  cp -rn runs/16-12-batch/segments runs/16-12-batch/prompts $D/
  env RESUME=1 $2 bash scripts/run_batch.sh unused 1 $D 2>&1 | tee $D.log
done
```

Setup note: `CONTEXT_FRAMES` also sets the split length (49 − context). In A, the
script would split into 30 × 48/49 frames, but existing segment files are kept, so
A reuses the original 34 × 44-frame segments. That is intended, so all three runs
use identical inputs.

Evaluation:

- Visual check of the bottom-left crop (as in the figure above) per segment.
- Optional metric: saturation or high-frequency energy inside the human masks
  per segment, relative to s000. A flat curve means no build-up.
- For A and B: how visible the boundary jumps are (playback around frames 44k).

### Results (2026-12-23)

All 34 segments of video 001 were run for A, B and C. "Original" is `regen-16-12`
(blur 1, no reset). One video, one seed. Lower is better in every row.

| | Original | A | B | C |
|---|---|---|---|---|
| Jump at segment boundaries, human pixels (LAB difference; source: 3.0) | 11.0 | 23.6 | **9.6 in chain**, 27.2 at resets | 16.9 |
| Coarse texture in people, > 40 px from any skeleton stroke | 9.3 | 6.6 | **6.6** | 12.0 |
| Same, 5-20 px from a stroke | 11.5 | 7.6 | 7.8 | 10.2 |
| Background error vs source | 8.6 | 6.0 | 7.4 | 8.2 |

Boundaries in B and C (last frame before, first frame after, last frame of the segment):

![boundary frames of B and C](img/2026-12-artefacts/exp_bc_boundaries.jpg)

- **A:** the chain is the cause. Segments stay clean, but people change at every boundary.
- **B:** best trade-off. Good continuity inside a group of three, texture at A's
  level, but a visible identity change at every reset.
- **C:** rejected. Stronger blur makes the model invent detail: worse blobs than the
  original in regions without a skeleton, and clothing switches inside the chain
  (s005, s025, s031).

Further observations:

- **Per-segment captions steer clothing.** In A, the right-hand seated person has a
  yellow coat in 13 of 22 segments whose prompt contains "yellow", and in 0 of 12
  without it. A "small dog" in the s015 caption appears in A and B. The captions also
  describe the real passengers' clothing (privacy).
- **No skeleton, worst artefacts.** The front-left person has no skeleton in the
  conditioning frames inspected; the carried frames are the only cue there.
- **Skeleton strokes outside the masks** (about 10% of stroke pixels) are rendered as
  coloured sticks, e.g. on the wood panel, also in A.
- **The background degrades too:** its error goes from about 6 to 7.5 to 8.8 over the
  first three chained segments, because the carried frames hold generated background.
- **Probable root cause (not tested):** `prepare_dataset.py` writes no known-frame
  masks, so the LoRA was probably never trained with carried frames.
- The colour anchor corrects a blue shift in almost every chained segment: it hides
  the drift, it does not stop it.

### Experiment D: B + consistent prompts + cleaner conditioning (run, best so far)

Settings of the run (`PROMPT_MODE=chained` was replaced afterwards, see experiment E):

| Setting | Change |
|---|---|
| `CONTEXT_RESET=3`, `CONTEXT_BLUR` 1 | as in B |
| `PROMPT_MODE=chained` | one general prompt per video (`prompts/ID_general.txt`); each segment prompt is written from the clip + general prompt + previous segment's prompt. No clothing or identity details; possible leaks are logged as `WARNING: possible appearance details` |
| `POSE_CLIP=4` | strokes more than 4 px outside the mask are cut (76% of the pixels that were > 4 px outside, on 12 sampled frames). Skeletons lying mostly outside every mask are kept: they may be people SAM3 missed |
| `CONTEXT_SOURCE_BG=1` | carried frames get the real background back outside the masks enlarged by 24 px |

The general prompt stays fixed so that a caption error cannot travel down the whole
chain. Prompts without clothing remove one cause of clothing changes but do not tell
the model what to draw, so resets will still show a change.

```bash
D=runs/exp_D; mkdir -p $D && head -1 runs/16-12-batch/manifest.txt > $D/manifest.txt
cp -rn runs/16-12-batch/segments $D/     # not the prompts: they must be regenerated
RESUME=1 bash scripts/run_batch.sh unused 1 $D 2>&1 | tee $D.log
```

Read `prompts/001_*` before trusting the run. About 35 min per segment; s000-s009
cover three resets. Compare with B: jump at resets (27.2), jump in chain (9.6),
sticks on the wood panel, background error at chain positions 2 and 3.

If the resets are still too visible: use a clean generated frame of s000 as the
reference image (untested; the LoRA was trained with gray reference images), or put
fixed invented clothing in the general prompt.

To reproduce the older behaviour: `CONTEXT_RESET=0 PROMPT_MODE=independent
POSE_CLIP=off CONTEXT_SOURCE_BG=0`.

### Experiment D results (2026-12-25)

All 34 segments of video 001, same seed and metrics as above. Lower is better,
except fine detail.

| | B | D |
|---|---|---|
| Jump inside a chain, human pixels (source: 3.0) | 9.6 | **7.4** |
| Jump at resets, human pixels | 27.2 | **22.0** |
| Jump at resets, colour/layout only (blurred, sigma 10) | 16.8 | **12.1** |
| Error on skeleton strokes outside the masks | 25.2 | **9.6** (surroundings: 8.4) |
| Background error at chain position 1 / 2 / 3 | 6.0 / 7.7 / 8.4 | 5.9 / 7.3 / **7.7** |
| Coarse texture far from skeleton, position 1 / 2 / 3 | 6.4 / 6.7 / 6.9 | 5.7 / 5.9 / **6.1** |
| Fine detail in people, position 1 / 2 / 3 (A: 5.9 / 5.9 / 6.0) | 5.9 / 5.6 / 5.5 | 5.7 / 5.1 / 4.9 |

Last frame before and first frame after three resets:

![D at the resets](img/2026-12-artefacts/exp_d_resets.jpg)

- The sticks are practically gone, and chains hold together better.
- **The decline inside a chain is now mostly lost detail** (-14% over three
  segments), not blobs. Suspects: `CONTEXT_BLUR=1` and the repeated VAE pass.
- **Resets:** from s006 on, the large seated people keep roughly the same clothes,
  but faces, headwear and details still change. The s002 and s003 prompts are
  identical and that reset is still the largest (29): prompts alone cannot fix it.
- **The chained prompts collapsed.** Only 29 of 34 are distinct, s002-s006 are
  word-for-word the same, only 1 of 34 still names the train or its passengers, and
  a carriage of more than 10 people became about 4. The previous prompt outweighed
  the clip. The stable text probably helped consistency, the wrong content did not.

### Experiment E: shared anchors for all resets (first tests successful)

Resets are visible because each group of three invents its people independently.
Generate the reset points together instead:

1. **Anchor pass:** one 49-frame window holding frame 0 plus, for each of the 11
   resets, the 4 source frames just before it (1 + 11 x 4 = 45 frames, matching Wan's
   latent grouping). One generation, so the people can be shared across the video.
2. **Groups:** the first segment of a group starts from its anchor as known frames;
   the last segment of the group before also gets those 4 frames as its known end.
   Both sides of a reset then meet in the same frames.

Cost: one extra generation (about 35 min) per video of this length. Risk: the window
jumps about 5 s between anchors and the LoRA was probably never trained on known
frames. So first run **only the anchor pass** and check whether people stay the same.

Implemented for the first tests; step 2 (groups tied to the anchors) is not:

- `scripts/anchor_pass.py`: the anchor pass alone, on D's conditioning.
- `PROMPT_MODE=shared`, new `run_batch.sh` default, replaces `chained`: the general
  prompt word for word plus at most two sentences on the action in the clip.
- `CONTEXT_BLUR=0` on s001-s002, starting from D's s000, with D's prompts.

```bash
bash scripts/run_exp_e_tests.sh runs/exp_D runs/exp_E    # about 1 h 50 min
```

Decide by:

- `anchors/sheet.jpg`: are the seated people the same in all 12 pictures? If yes,
  implement step 2.
- `noblur/`: fine detail at chain positions 2 / 3 against D's 5.1 / 4.9 (averages over
  all groups; compare with D's own s001 / s002), without new blobs.

If the anchor pass fails: fine-tune the LoRA with random known frames (needs mask
support in the training data and patch).

### Experiment E results (2026-12-26)

**Anchor pass: works.** The large seated people keep face, hair and clothes in all
pictures, over the full 60 s:

![anchors](img/2026-12-artefacts/exp_e_anchors.jpg)

Change between neighbouring resets (LAB difference, blurred with sigma 10; the source
row is real movement, i.e. the floor):

| | All people | Front-left group | Centre person |
|---|---|---|---|
| D, last frame before each reset | 11.4 | 12.5 | 10.0 |
| **Anchors** | **5.3** | **2.4** | **3.6** |
| Source | 4.2 | 2.6 | 2.4 |

- Moving people are soft or ghosted, mostly in the first frame of a group of four
  (frame-to-frame change: 1.1 in the still half of the people pixels, 5.6 in the 15%
  that move most). Still people are clean.
- Background error is a little higher than in D's fresh segments (6.8 vs 5.8).
- People who are only briefly visible are not anchored by this.

**No blur: works.** s001-s002 from the same s000, D's prompts, one group only:

| | s000 | s001 | s002 |
|---|---|---|---|
| Fine detail, D (blur 1) | 5.5 | 4.8 | 4.5 |
| Fine detail, blur 0 | 5.5 | **5.6** | **5.7** |
| Coarse texture far from skeleton, D | 7.4 | 7.0 | 7.2 |
| Coarse texture far from skeleton, blur 0 | 7.4 | **6.2** | **6.2** |
| Jump into the segment, D / blur 0 | - | 10.1 / 10.6 | 9.8 / 10.8 |

![blur 1 vs blur 0](img/2026-12-artefacts/exp_e_noblur.jpg)

The blur caused the softening. No blobs came back within three segments.

**Shared prompts: stable, but thin.** The general prompt gives no number of people, and
only 10 of 34 segment prompts are distinct. Harmless in the anchor pass.

### Experiment F: full video tied to the anchors (s000-s005 successful)

- Anchor pass first, once per video. More than 12 resets need several windows.
- First segment of a group: the 4 anchor frames as known start (oldest one repeated to
  fill the 5 context frames).
- Last segment of a group: the same moment as known end. The known end must fill the
  last latent (window frames 45-48). 44-frame segments fit; for 43-frame segments use
  the last 3 anchor frames plus the last one repeated as padding.
- `CONTEXT_BLUR=0`, `CONTEXT_RESET=3`, `PROMPT_MODE=shared`.
- s000 starts from the anchor picture of frame 0, otherwise its people would have to
  turn into the anchor people by the end of s002.
- Colour reference per group: mean of its start and end anchor. Not one reference for
  the whole video: the people's mean lightness rises from 42 to 46 over the anchors.
  Neighbouring groups share an anchor, so their references differ by at most about 1.
- Test s000-s005 first (one reset, about 3.5 h), then the full video (about 20 h).

```bash
bash scripts/run_exp_f.sh runs/exp_D runs/exp_E runs/exp_F               # s000-s005
SEGMENTS=0 bash scripts/run_exp_f.sh runs/exp_D runs/exp_E runs/exp_F    # continue with all
```

Code: `scripts/prepare_anchor_tails.py` (anchors to known frames), `demo.py
--end_context` (known end), `scripts/run_exp_f.sh`. Not part of `run_batch.sh` yet: that
needs the conditioning of all segments before the first one is generated.

Decide by: jump at the reset close to the jump inside a chain (D: 22.0 vs 7.4), no
visible pull towards the anchor at the end of s002, fine detail flat over the group.

### Experiment F results, s000-s005 (2026-12-26)

- **The seated people stay the same across the reset** and through both groups.
- **The remaining break moved.** Jump of the human pixels at the s002/s003 reset: 28.8
  in D, 11.6 in F. But where the known end begins, 4 frames earlier, there is a new
  snap (14.8 in s002, 15.4 in s005; background 7.6 against a usual 1.5). The model does
  not steer towards the known end early enough.
- **People who enter between two anchors are not anchored.** The centre person sits
  down in s001 with an invented red hat and becomes the anchor person at the end of
  s002.
- No blobs. Fine detail rises along the groups (5.5 to 6.2 in s000-s002, 6.4 to 7.1 in
  s003-s005; D: falls to 4.6): slight over-sharpening, to be watched in the full run.

Fix for the snaps, after generation and without GPU: `scripts/smooth_joins.py` moves
the frame on the other side of a join along the motion of the source video and mixes it
in over 12 frames.

| Jump, human pixels | Generated | Softened | Source |
|---|---|---|---|
| Segment starts s001-s005 | 7.0-11.6 | 1.1-3.8 | 1.9-4.4 |
| Into the known end, s002 / s005 | 14.8 / 15.4 | 4.2 / 2.6 | 3.6 / 2.3 |
| Background, all joins | 5.1-13.2 | 0.4-1.2 | |

Mixed frames lose some fine detail (6.9 to 5.8, still above D's chained segments).
Around frame 127, generated above, softened below:

![join before and after softening](img/2026-12-artefacts/exp_f_join.jpg)

`run_exp_f.sh` now writes the softened video (`ID_NNseg.mp4`) and the unsoftened one
(`ID_NNseg_raw.mp4`). s008 is the first 43-frame segment with a known end; that case is
covered by unit tests only so far.

### Follow-up ideas, noted before the results

- If A is clean and C is not, the loop must be cut, not dampened. Options:
  - periodic reset (B), possibly with a crossfade over the reset boundary;
  - carry fewer frames (1 instead of 5) to reduce the weight of the previous
    output;
  - give the human regions an appearance anchor that does not come from the
    chain, e.g. a reference image taken from a clean early segment instead of the
    gray overlay frame.
- If C helps substantially: tune sigma (2–6), or soften only mid/high frequencies.
- Independently of the above: better masks and pose in crowded scenes (section 4)
  reduce how much the model depends on carried frames.

---

## 3. Segments with no people (fixed)

### Problem

The StructHuman leak guard (`overlay.check_mask_coverage`) hard-fails when any
frame has an empty human mask. The assumption: an empty mask means the segmenter
missed someone, who would then appear unmasked in the output. That assumption is
wrong for segments that really contain nobody (empty carriage, camera on an empty
scene). Video 003 failed on s000 with "person found in 0/44 frames", and the
whole video was lost. The same rule also failed segments where someone leaves the
frame partway through.

### Fix

A second, independent detector decides whether an empty mask is correct:

- For each frame with an empty mask, check the DWPose rendering
  (`overlay.pose_has_person`: at least 50 skeleton pixels).
- No mask and no skeleton: the frame is genuinely empty, so it is accepted.
- No mask but a skeleton: a real segmenter miss, so it still hard-fails.
- **Every** frame empty: generation is skipped. The source frames pass through
  unchanged, written at the generation size, frame rate and encoder settings so the
  segments still join. A tail and the chain's colour anchor are saved, so the next
  segment continues normally. `meta.json` records `"skipped": "no person in the clip"`.

Remaining risk: a person missed by **both** SAM3 and DWPose would pass through
unmasked. That is lower than with one detector, but not zero.

---

## 4. Mask and pose quality in crowded scenes (open, privacy-relevant)

The Schienenbus footage is far denser than typical training clips (more than 10
people, heavy overlap, people cut off by the frame edge, many seen from behind).
Observed in the `regen-16-12` conditioning video:

- **Merged masks:** neighbouring people become one large gray region.
- **Wrong or missing skeletons:** limbs connected across different people; no
  skeleton for people seen from behind or partly hidden.
- **People apparently not masked at all.** Video 001, frames around 176–220: a
  seated person in jeans in the middle, and a head by the window on the right,
  show real pixels in the conditioning video. Also seen on 2026-12-23: the brown
  shoulder bag in s000 and people at the back in s008.

![conditioning, video 001 frames 176–240](img/2026-12-artefacts/seg_cond.png)

The leak guard only catches frames where the mask is empty everywhere, not
individual people missing from a non-empty mask. Since this is a privacy issue,
check such frames before outputs are used.

Possible directions:

- Compare per-person detection counts between DWPose and SAM3 per frame, and flag
  frames where DWPose sees more people than SAM3 has masks.
- Try `--segmenter grounded_sam2`, or lower SAM3 thresholds, on dense scenes.
- Dilate masks more generously in crowded frames.

---

## 5. Frame-rate probing for variable-frame-rate camera recordings (fixed)

### Problem

`run_batch.sh` derived the frame stride from ffprobe's `r_frame_rate`. For the raw
AXIS recordings this reported roughly double the real rate (about 48 for 24 fps
video), so:

- stride 2 instead of 1: half of the frames were dropped (1448 frames → 17
  segments of 84/86 source frames instead of about 33 × 44);
- `fps_out = reported fps / stride = 24` for content that was effectively 12 fps:
  the output would have played at **2× speed** at half the length.

### Fix

`probe_video` now uses `avg_frame_rate` (frames ÷ duration) and falls back to
`r_frame_rate` only when that is missing. Batches split with the wrong stride must
be re-split, not resumed: existing segment files are kept on resume, which would
mix old long segments with new short ones.

Note: `regenhuman/frames.probe_fps` (cv2) is still used inside `demo.py` for the
conditioning video's frame rate. The batch passes `--frame_stride` and `--fps_out`
explicitly, so the generated output is not affected. Standalone `demo.py` runs on
such files may still pick the wrong stride.

---

## Summary

| # | Problem | Status |
|---|---|---|
| 1 | Artefacts build up along the carry-over chain in human regions | open: D is best so far; resets still visible, shared anchors and no blur both work in isolation (experiment E); groups tied to the anchors plus softened joins work on s000-s005 (experiment F); next: full video |
| 3 | Segments without people fail the leak guard | fixed (DWPose second check, pass-through) |
| 4 | Merged/missing masks and broken pose in crowded scenes; possible unmasked people | open, privacy-relevant |
| 5 | `r_frame_rate` on VFR recordings doubled the stride and the playback speed | fixed (`avg_frame_rate`) |
