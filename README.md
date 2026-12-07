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

`lyrics`: one line per segment, the words sung in that segment. It replaces `{lyric}` in the prompt template.
`shots`: one line per segment, the camera and action for that segment. It replaces `{shot}`. With fewer lines than
segments the last line is reused.

Other placeholders: `{end}`, `{end_minus}` (clip end time and end minus 0.2 s, in `SS.mmm` form), `{segment}`, `{segments}`.

## Cut or no cut between segments

`continue_from_previous` on the Song Segment node:

- **OFF**: every segment is a new shot. There is a cut at each segment border. Use `shots` to make each one different.
- **ON**: from segment 2 on, the clip starts on the last frame of the previous segment, so the video goes on without a cut.
  The node gives that frame (`previous_frame`) and a switch (`continue`); wire them into two core
  `Add Guide for MiniMax H3` nodes (one per sampling pass, each on that pass's latent) behind a core `Switch` node.
  Write the `shots` line as what happens next, not as a new opening shot.

To re-do one segment: set `segment_index` to it (fixed), run once, then turn `join_now` ON on the Join node and run again.

## Notes

- With `continue_from_previous` ON the first frame of a segment repeats the last frame of the previous one (one frame, 1/24 s).
- The lock uses ComfyUI's own masked sampling for MiniMax H3 (a noise mask on the audio stream). No model patch.
- No network access, no external programs. Joining uses PyAV, which ComfyUI ships with.
