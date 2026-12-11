# H3 Song Segments

Three ComfyUI nodes for MiniMax H3 music videos that follow an existing song.

| Node | What it does |
|---|---|
| **H3 Song Segment** | Takes the whole song. Gives the audio for this run (cut exactly to the video length), the frame count, the prompt for this segment and the file name to save it under. |
| **H3 Song Audio Lock** | Puts that audio into the H3 audio+video latent and locks it. The sampler generates video only, the model still listens to the audio. |
| **H3 Song Join** | After the last segment: joins the saved clips without re-encoding and lays the original song under the whole video in one piece. |

## Install

- **ComfyUI Manager:** open Custom Nodes Manager, search for `H3 Song Segments`, install, restart ComfyUI.
- **comfy-cli:** `comfy node install comfyui-h3-song-segments`
- **By hand:** `git clone https://github.com/RasmonT/comfyui-h3-song-segments` into `ComfyUI/custom_nodes`, restart ComfyUI.

Needs ComfyUI 0.44.0 or newer. Nothing else is installed: the pack has no pip dependencies.

## What you need

The nodes work on MiniMax H3 audio+video latents, so you need a working MiniMax H3 setup in ComfyUI:

- a MiniMax H3 diffusion model that generates video with audio, and its text encoder,
- the MiniMax H3 **video VAE** and **audio VAE** (the Audio Lock node encodes the song with the audio VAE),
- core MiniMax H3 nodes that come with ComfyUI (Reference to Video / Image to Video / Empty AV Latent, Add Guide).

To save each segment you also need a node that writes an mp4 with the given file name prefix, for example
Video Combine from VideoHelperSuite. The three nodes of this pack need no other node pack.

## One clip

`whole_song` OFF. `start_time` = where the clip starts in the song, `duration` = its length (max 15 s).

## Whole song

1. `whole_song` ON. `duration` = length of one segment, `final_duration` = total length (0 = to the end of the song).
2. Leave `segment_index` at 0 with "increment" after generate.
3. The report output says how many runs to queue. Queue that many.
4. After the last run the full video is saved as `<project>_FULL_00001.mp4`.

Each run makes one segment. Segment lengths are rounded to the model's frame grid (17k + 5 frames at 24 fps),
and the audio for each segment is cut to exactly that length, so the segments line up with the song without drift.

`lyrics_per_segment`: one line = one segment = one clip = one Run. Line 1 is the words sung in segment 1, line 2 in
segment 2, and so on. It replaces `{lyric}` in the prompt template.
`camera_per_segment`: one line = one segment = one clip = one Run. Line 1 is the camera and action for segment 1, and
so on. It replaces `{camera}`. With fewer lines than segments the last line is reused.

Neither box is a list of shots inside one clip; see [Segment vs shot](#segment-vs-shot).

`{shot}` is the old name of `{camera}` and still works. Other placeholders: `{end}`, `{end_minus}` (clip end time and end minus 0.2 s, in `SS.mmm` form), `{segment}`, `{segments}`.

## Cut or no cut between segments

`continue_from_previous` on the Song Segment node:

- **OFF**: every segment is a new shot. There is a cut at each segment border. Use `camera_per_segment` to make each one different.
- **ON**: from segment 2 on, the clip starts on the last frame of the previous segment, so the video goes on without a cut.
  The node gives that frame (`previous_frame`) and a switch (`continue`); wire them into two core
  `Add Guide for MiniMax H3` nodes (one per sampling pass, each on that pass's latent) behind a core `Switch` node.
  Write the `camera_per_segment` line as what happens next, not as a new opening shot.

## Segment vs shot

The two words mean different things here:

- A **segment** is one clip made by one Run (max 15 s). The node cuts the song into segments.
- A **shot** is a `[Shot N]` block of the MiniMax H3 prompt format: one camera set-up **inside** a clip. One clip can
  hold several shots.

So there are two ways to get several shots in a video:

**A) Several shots inside one clip.** Write several `[Shot N]` blocks with your own times in the prompt template.
All of them belong to the same segment (max 15 s). The last shot can end with `{end}` / `{end_minus}` so that it
always closes on the real end of the clip. Example with two shots:

```
detailed_description:
A realistic music-video performance.
[Shot 1] 00:00.000-00:07.000. Medium shot, the camera is still. From 00:00.200 to 00:06.800 <Subject 1> (S1) sings to the camera with accurate lip sync: <d>[English] the words sung in the first seven seconds</d>
[Shot 2] 00:07.000-{end}. Close-up on the face. From 00:07.200 to {end_minus} <Subject 1> (S1) keeps singing with accurate lip sync: <d>[English] the words sung in the rest of the clip</d> {camera}
```

`{lyric}` holds the whole line of the segment, so with several shots write the words of each shot by hand as above,
or put `{lyric}` into one shot only. Not tested yet: whether lip sync to the locked song stays exact across a cut
inside one segment.

**B) Several segments.** `whole_song` ON, one line per segment in `lyrics_per_segment` and `camera_per_segment`.
Every segment is its own clip and its own Run; with `continue_from_previous` OFF there is a cut at each border.

Both can be combined: several segments, each with several `[Shot N]` blocks in the template. The template is the
same for every segment, so the shot times in it are the same in every segment.

To re-do one segment: set `segment_index` to it (fixed), run once, then turn `join_now` ON on the Join node and run again.

## Notes

- With `continue_from_previous` ON the first frame of a segment repeats the last frame of the previous one (one frame, 1/24 s).
- The lock uses ComfyUI's own masked sampling for MiniMax H3 (a noise mask on the audio stream). No model patch.
- No network access, no external programs. Joining uses PyAV, which ComfyUI ships with.

## Changelog

- **0.2.0** - Inputs of H3 Song Segment renamed: `lyrics` -> `lyrics_per_segment`, `shots` -> `camera_per_segment`
  (same order, same meaning). New placeholder `{camera}`; `{shot}` still works. Tooltips and README now say plainly
  that one line is one segment, not a shot inside the clip. **Workflows saved with 0.1.x open with these two
  boxes empty: type the lyrics and camera lines in again.** If you send prompts through the API, use the new input names.
- **0.1.1** - Icon added.
- **0.1.0** - First release.
