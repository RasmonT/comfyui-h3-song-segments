"""H3 Song Segments for ComfyUI.

Three nodes for MiniMax H3 music videos driven by an existing song:

  H3 Song Segment     picks the part of the song for this run, gives the frame count,
                      the prompt for this segment and the file name to save it under
  H3 Song Audio Lock  puts that audio into the H3 audio+video latent and locks it,
                      so the model generates video only (lip-sync to the exact audio)
  H3 Song Join        after the last segment, joins the saved clips and lays the
                      original song under the whole video in one piece

The lock itself uses ComfyUI's own masked sampling for MiniMax H3 (a noise mask on the
audio stream); no model patch is needed.
"""
import os

import torch
import torch.nn.functional as F

import comfy.nested_tensor
import folder_paths

from .plan import FPS, build_plan, seconds_tag

try:
    import comfy.audio as _comfy_audio
    _resample = _comfy_audio.resample
except Exception:  # older ComfyUI
    import torchaudio
    _resample = torchaudio.functional.resample


class _AnyType(str):
    def __ne__(self, other):
        return False


ANY = _AnyType("*")

NO_LYRIC_TEXT = "the words heard in the locked audio"
NO_CAMERA_TEXT = "The camera stays steady on the singer."

DEFAULT_TEMPLATE = """subject_definitions:
<Subject 1> is the singer, the person from <Picture 1>; face, hair and outfit follow <Picture 1>.
<Subject 2> is the location: describe it here.

summary:
[reference generation] One continuous music-video performance shot in <Subject 2>: <Subject 1> sings the locked audio to the camera with accurate lip sync.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair and outfit from <Picture 1> are retained.

detailed_description:
A realistic music-video performance, one continuous take.
[Shot 1] 00:00.000-{end}. From 00:00.200 to {end_minus} <Subject 1> (S1) sings to the camera with accurate lip sync to every word: <d>[English] {lyric}</d> Natural small movements in time with the music. {camera}

overall_soundscape:
The singer's voice, close and clear.

non_diegetic_music:
N/A"""


def _song_slice(waveform, sample_rate, start_seconds, frames):
    """Cut exactly frames / FPS seconds starting at start_seconds; pad with silence past the end."""
    start = max(0, round(start_seconds * sample_rate))
    length = round(frames / FPS * sample_rate)
    piece = waveform[..., start:start + length]
    if piece.shape[-1] < length:
        piece = F.pad(piece, (0, length - piece.shape[-1]))
    return piece.contiguous()


class H3SongSegment:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The whole song (do not trim it before this node)."}),
                "start_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01,
                                         "tooltip": "Second of the song where the video starts."}),
                "duration": ("FLOAT", {"default": 15.0, "min": 1.0, "max": 15.09, "step": 0.01,
                                       "tooltip": "Length of one clip in seconds (max 15). It is rounded up to the model's frame grid."}),
                "whole_song": ("BOOLEAN", {"default": False, "label_on": "ON: whole song, one segment per run",
                                           "label_off": "OFF: one clip",
                                           "tooltip": "ON: every run makes the next segment until final_duration is covered."}),
                "final_duration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01,
                                             "tooltip": "Only with whole_song ON: total length of the final video in seconds. 0 = to the end of the song."}),
                "continue_from_previous": ("BOOLEAN", {"default": False, "label_on": "ON: continue from the last frame (no cut)",
                                                       "label_off": "OFF: every segment is a new shot (cut)",
                                                       "tooltip": "Only with whole_song ON, from segment 2 on: the clip starts on the last frame of the previous segment."}),
                "segment_index": ("INT", {"default": 0, "min": 0, "max": 9999, "control_after_generate": True,
                                          "tooltip": "Only with whole_song ON: which segment this run makes (0 = first). Leave on 'increment' and queue as many runs as the report says."}),
                "project": ("STRING", {"default": "H3_song/song",
                                       "tooltip": "Folder/name inside the output folder. Segments are saved as <project>_seg01, _seg02, ..."}),
                "prompt_template": ("STRING", {"multiline": True, "default": DEFAULT_TEMPLATE,
                                               "tooltip": "Placeholders: {lyric} {camera} {end} {end_minus} {segment} {segments}. "
                                                          "{shot} still works and means the same as {camera}."}),
                "lyrics_per_segment": ("STRING", {"multiline": True, "default": "",
                                                  "tooltip": "One line = one segment = one clip = one Run. This is not a shot inside the clip. "
                                                             "Line 1 is the words sung in segment 1, line 2 in segment 2, and so on. Goes into {lyric}."}),
                "camera_per_segment": ("STRING", {"multiline": True, "default": "",
                                                  "tooltip": "One line = one segment = one clip = one Run. This is not a shot inside the clip. "
                                                             "Line 1 is the camera and action for segment 1, line 2 for segment 2, and so on. "
                                                             "Goes into {camera}. With fewer lines than segments the last line is reused. "
                                                             "For several shots inside one clip, write [Shot 1], [Shot 2] ... in the prompt template."}),
            }
        }

    RETURN_TYPES = ("AUDIO", "INT", "STRING", "STRING", "H3_SONG_PLAN", "STRING", "IMAGE", "BOOLEAN")
    RETURN_NAMES = ("audio", "frames", "prompt", "filename_prefix", "plan", "report", "previous_frame", "continue")
    FUNCTION = "segment"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # the previous segment's file is read from disk, so the result can change without any input changing
        if kwargs.get("whole_song") and kwargs.get("continue_from_previous"):
            return float("nan")
        return ""
    CATEGORY = "MiniMax H3/Song"
    DESCRIPTION = ("Picks the part of a song for this run. Gives the audio cut exactly to the video length, "
                   "the frame count, the prompt for this segment and the file name to save it under.")

    def segment(self, audio, start_time, duration, whole_song, final_duration, continue_from_previous,
                segment_index, project, prompt_template, lyrics_per_segment="", camera_per_segment=""):
        waveform = audio["waveform"]
        sample_rate = int(audio["sample_rate"])
        song_seconds = waveform.shape[-1] / sample_rate
        remaining = song_seconds - float(start_time)
        if remaining <= 0:
            raise ValueError("start_time {:.2f} s is past the end of the song ({:.2f} s).".format(start_time, song_seconds))

        frames_list = build_plan(duration, whole_song, final_duration, remaining)
        count = len(frames_list)
        index = int(segment_index) if whole_song else 0
        if index >= count:
            raise ValueError(
                "All {} segments are already done (segment_index is {}). Set segment_index back to 0 to start again."
                .format(count, index))

        frames = frames_list[index]
        frames_before = sum(frames_list[:index])
        segment_start = float(start_time) + frames_before / FPS
        seconds = frames / FPS

        piece = _song_slice(waveform, sample_rate, segment_start, frames)
        padded = max(0.0, segment_start + seconds - song_seconds)

        lines = [line.strip() for line in lyrics_per_segment.splitlines() if line.strip()]
        lyric = lines[index] if index < len(lines) else ""
        camera_lines = [line.strip() for line in camera_per_segment.splitlines() if line.strip()]
        camera = camera_lines[min(index, len(camera_lines) - 1)] if camera_lines else NO_CAMERA_TEXT
        prompt = (prompt_template
                  .replace("{lyric}", lyric or NO_LYRIC_TEXT)
                  .replace("{camera}", camera)
                  .replace("{shot}", camera)   # old name of {camera}, kept so that older templates keep working
                  .replace("{end_minus}", seconds_tag(seconds - 0.2))
                  .replace("{end}", seconds_tag(seconds))
                  .replace("{segments}", str(count))
                  .replace("{segment}", str(index + 1)))

        project = project.strip().replace("\\", "/").strip("/") or "H3_song/song"
        prefix = "{}_seg{:02d}".format(project, index + 1) if whole_song else project

        use_previous = bool(whole_song and continue_from_previous and index > 0)
        previous_frame = torch.zeros(1, 64, 64, 3)
        previous_name = ""
        if use_previous:
            from . import joiner
            previous_path = joiner.find_segment_file(folder_paths.get_output_directory(), project, index)
            if previous_path is None:
                raise ValueError(
                    "continue_from_previous is ON but there is no saved video for segment {} ({}_seg{:02d}_*.mp4). "
                    "Run that segment first, or turn continue_from_previous OFF.".format(index, project, index))
            previous_frame = torch.from_numpy(joiner.last_frame_rgb(previous_path)).float().div(255.0).unsqueeze(0)
            previous_name = os.path.basename(previous_path)

        total_frames = sum(frames_list)
        report = [
            "Segment {} of {}".format(index + 1, count),
            "Song part: {:.3f} s to {:.3f} s  ({} frames = {:.3f} s)".format(
                segment_start, segment_start + seconds, frames, seconds),
            "Saved as: {}".format(prefix),
        ]
        if whole_song:
            report.append("Whole video: {} segments, {} frames = {:.3f} s. Queue {} runs in total.".format(
                count, total_frames, total_frames / FPS, count))
            report.append("Frames per segment: {}".format(", ".join(str(f) for f in frames_list)))
            if not lyric:
                report.append("No lyrics line for this segment (line {} of lyrics_per_segment is empty).".format(index + 1))
        if use_previous:
            report.append("Starts on the last frame of {} (no cut).".format(previous_name))
        elif whole_song and continue_from_previous:
            report.append("First segment: nothing to continue from.")
        if padded > 0.0005:
            report.append("The song ends {:.3f} s before this clip does; the rest is silence.".format(padded))

        plan = {
            "project": project, "whole_song": bool(whole_song), "index": index, "count": count,
            "frames": list(frames_list), "fps": FPS, "start_time": float(start_time),
        }
        out_audio = {"waveform": piece, "sample_rate": sample_rate}
        return (out_audio, frames, prompt, prefix, plan, "\n".join(report), previous_frame, use_previous)


class H3SongAudioLock:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "av_latent": ("LATENT", {"tooltip": "The MiniMax H3 audio+video latent (from Reference to Video / Image to Video / Empty AV Latent)."}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE."}),
                "audio": ("AUDIO", {"tooltip": "The audio the video must follow, already cut to the clip length."}),
            }
        }

    RETURN_TYPES = ("LATENT", "AUDIO")
    RETURN_NAMES = ("av_latent", "audio")
    FUNCTION = "lock"
    CATEGORY = "MiniMax H3/Song"
    DESCRIPTION = ("Encodes the given audio into the H3 latent and locks it: the sampler then generates "
                   "the video only, while the model still listens to the audio (lip-sync to the exact song).")

    def lock(self, av_latent, audio_vae, audio):
        samples = av_latent.get("samples")
        if samples is None or not getattr(samples, "is_nested", False):
            raise ValueError("H3 Song Audio Lock needs a MiniMax H3 audio+video latent, not a plain video or image latent.")
        streams = samples.unbind()
        if len(streams) < 2:
            raise ValueError("H3 Song Audio Lock needs a latent with both a video and an audio stream.")
        video_latent, audio_template = streams[0], streams[1]

        waveform = audio["waveform"][:1]
        sample_rate = int(audio["sample_rate"])
        if waveform.shape[1] == 1:
            waveform = waveform.repeat(1, 2, 1)
        elif waveform.shape[1] > 2:
            waveform = waveform[:, :2]
        vae_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
        if sample_rate != vae_rate:
            waveform = _resample(waveform, sample_rate, vae_rate)

        target_t = audio_template.shape[-1]
        # a short clip is completed with silence in the audio itself, never with zeros in the latent
        needed = target_t * (vae_rate // 40)
        if waveform.shape[-1] < needed:
            waveform = F.pad(waveform, (0, needed - waveform.shape[-1]))

        locked_audio = audio_vae.encode(waveform.movedim(1, -1))
        if locked_audio.shape[1:-1] != audio_template.shape[1:-1]:
            raise ValueError("The audio VAE gave a latent of shape {} but this model expects {}. Is this the MiniMax H3 audio VAE?"
                             .format(tuple(locked_audio.shape), tuple(audio_template.shape)))
        if locked_audio.shape[-1] > target_t:
            locked_audio = locked_audio[..., :target_t]
        elif locked_audio.shape[-1] < target_t:
            locked_audio = F.pad(locked_audio, (0, target_t - locked_audio.shape[-1]))
        if audio_template.shape[0] > 1 and locked_audio.shape[0] == 1:
            locked_audio = locked_audio.repeat(audio_template.shape[0], 1, 1, 1)

        locked = dict(av_latent)
        locked["samples"] = comfy.nested_tensor.NestedTensor((video_latent, locked_audio))
        locked["noise_mask"] = comfy.nested_tensor.NestedTensor(
            (torch.ones_like(video_latent), torch.zeros_like(locked_audio)))
        return (locked, audio)


class H3SongJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": ("H3_SONG_PLAN", {"tooltip": "From H3 Song Segment."}),
                "audio": ("AUDIO", {"tooltip": "The whole song (the same one that goes into H3 Song Segment)."}),
            },
            "optional": {
                "after_save": (ANY, {"tooltip": "Connect the save node's output here so the join runs after the clip is saved."}),
                "join_now": ("BOOLEAN", {"default": False, "label_on": "join now", "label_off": "join after the last segment",
                                         "tooltip": "ON: join the saved segments right now (use after re-doing a single segment)."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "report")
    FUNCTION = "join"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3/Song"
    DESCRIPTION = ("After the last segment: joins the saved segment videos (no re-encode) and lays the original "
                   "song under the whole video in one piece. Saves <project>_FULL_00001.mp4.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def join(self, plan, audio, after_save=None, join_now=False):
        from . import joiner

        if not plan.get("whole_song"):
            return ("", "One-clip mode: nothing to join.")
        index, count = plan["index"], plan["count"]
        if index != count - 1 and not join_now:
            return ("", "Segment {} of {} saved. The full video is joined after the last segment.".format(index + 1, count))

        output_dir = folder_paths.get_output_directory()
        paths, missing = joiner.find_segment_files(output_dir, plan["project"], count)
        if missing:
            raise ValueError("Cannot join: no saved video for segment(s) {}. Run those segments first (set segment_index to {})."
                             .format(", ".join(str(m) for m in missing), missing[0] - 1))

        frames = plan["frames"]
        sample_rate = int(audio["sample_rate"])
        song = _song_slice(audio["waveform"][0], sample_rate, plan["start_time"], sum(frames))
        out_path = joiner.next_output_path(output_dir, plan["project"])
        frame_counts, mode = joiner.join_segments(paths, out_path, song.cpu().float().numpy(), sample_rate, fps=plan["fps"])

        report = [
            "Joined {} segments -> {}".format(count, os.path.relpath(out_path, output_dir)),
            "{} frames = {:.3f} s, video {}".format(sum(frame_counts), sum(frame_counts) / plan["fps"],
                                                    "copied without re-encoding" if mode == "copy" else "re-encoded (segments had different settings)"),
        ]
        wrong = ["segment {}: {} frames, expected {}".format(i + 1, got, want)
                 for i, (got, want) in enumerate(zip(frame_counts, frames)) if got != want]
        if wrong:
            report.append("WARNING, the audio will drift: " + "; ".join(wrong))
        return {"ui": {"text": ["\n".join(report)]}, "result": (out_path, "\n".join(report))}


NODE_CLASS_MAPPINGS = {
    "H3SongSegment": H3SongSegment,
    "H3SongAudioLock": H3SongAudioLock,
    "H3SongJoin": H3SongJoin,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SongSegment": "H3 Song Segment",
    "H3SongAudioLock": "H3 Song Audio Lock",
    "H3SongJoin": "H3 Song Join",
}
