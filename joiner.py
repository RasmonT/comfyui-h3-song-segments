"""Join saved segment videos into one file and lay the original song under it.

Video packets are copied (no re-encode, no quality loss). Audio is encoded once from
the original song, so there are no audio seams. Uses PyAV, which ComfyUI ships with.
"""
import glob
import os
import re
from fractions import Fraction

import av
import numpy as np


def find_segment_files(output_dir, project, count):
    """Newest saved video for each segment 1..count. Returns (paths, missing_numbers)."""
    folder = os.path.join(output_dir, os.path.dirname(project))
    base = os.path.basename(project)
    paths, missing = [], []
    for number in range(1, count + 1):
        pattern = os.path.join(glob.escape(folder), "{}_seg{:02d}_*.mp4".format(glob.escape(base), number))
        candidates = [p for p in glob.glob(pattern) if not p.endswith("-audio.mp4")]
        if not candidates:  # only the with-audio copy exists
            candidates = glob.glob(pattern)
        if not candidates:
            missing.append(number)
            continue
        paths.append(max(candidates, key=os.path.getmtime))
    return paths, missing


def next_output_path(output_dir, project):
    folder = os.path.join(output_dir, os.path.dirname(project))
    os.makedirs(folder, exist_ok=True)
    base = os.path.basename(project)
    used = [0]
    for path in glob.glob(os.path.join(glob.escape(folder), glob.escape(base) + "_FULL_*.mp4")):
        match = re.search(r"_FULL_(\d+)\.mp4$", path)
        if match:
            used.append(int(match.group(1)))
    return os.path.join(folder, "{}_FULL_{:05d}.mp4".format(base, max(used) + 1))


def count_frames(path):
    with av.open(path) as container:
        stream = container.streams.video[0]
        return sum(1 for packet in container.demux(stream) if packet.dts is not None)


def _same_settings(paths):
    reference = None
    for path in paths:
        with av.open(path) as container:
            ctx = container.streams.video[0].codec_context
            key = (ctx.name, ctx.width, ctx.height, bytes(ctx.extradata or b""))
        if reference is None:
            reference = key
        elif key != reference:
            return False
    return True


def _copy_video(paths, out, out_video, fps):
    """Packet copy: no re-encode. Needs identical encoder settings in every segment."""
    frame_ticks = Fraction(90000, fps)
    frame_counts, frames_before = [], 0
    for path in paths:
        with av.open(path) as container:
            stream = container.streams.video[0]
            offset = int(frames_before * frame_ticks)
            count = 0
            for packet in container.demux(stream):
                if packet.dts is None:
                    continue
                packet.pts = int(packet.pts * stream.time_base * 90000) + offset
                packet.dts = int(packet.dts * stream.time_base * 90000) + offset
                if packet.duration:
                    packet.duration = int(packet.duration * stream.time_base * 90000)
                packet.time_base = Fraction(1, 90000)
                packet.stream = out_video
                out.mux(packet)
                count += 1
            frame_counts.append(count)
            frames_before += count
    return frame_counts


def _reencode_video(paths, out, out_video, fps, width, height):
    """Fallback when segments were saved with different encoder settings: decode and encode once."""
    frame_counts, index = [], 0
    for path in paths:
        with av.open(path) as container:
            stream = container.streams.video[0]
            if (stream.codec_context.width, stream.codec_context.height) != (width, height):
                raise ValueError(
                    "Segment {} is {}x{} but the first segment is {}x{}. All segments must have the same size.".format(
                        os.path.basename(path), stream.codec_context.width, stream.codec_context.height, width, height))
            count = 0
            for frame in container.decode(stream):
                frame = frame.reformat(width, height, "yuv420p")
                frame.pts = index
                frame.time_base = Fraction(1, fps)
                frame.pict_type = av.video.frame.PictureType.NONE
                for packet in out_video.encode(frame):
                    out.mux(packet)
                index += 1
                count += 1
            frame_counts.append(count)
    for packet in out_video.encode(None):
        out.mux(packet)
    return frame_counts


def _write_song(out, out_audio, song, sample_rate):
    song = np.asarray(song, dtype=np.float32)
    if song.ndim == 1:
        song = song[None]
    if song.shape[0] == 1:
        song = np.repeat(song, 2, axis=0)
    song = np.ascontiguousarray(song[:2])
    total = song.shape[1]
    chunk = out_audio.codec_context.frame_size or 1024
    position = 0
    while position < total:
        block = song[:, position:position + chunk]
        if block.shape[1] < chunk:
            block = np.pad(block, ((0, 0), (0, chunk - block.shape[1])))
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(block), format="fltp", layout="stereo")
        frame.sample_rate = int(sample_rate)
        frame.pts = position
        frame.time_base = Fraction(1, int(sample_rate))
        for packet in out_audio.encode(frame):
            out.mux(packet)
        position += chunk
    for packet in out_audio.encode(None):
        out.mux(packet)


def join_segments(paths, out_path, song, sample_rate, fps=24, audio_bitrate=192000, crf=17):
    """Concatenate `paths` into out_path with `song` as the soundtrack.

    song: float32 numpy array [channels, samples], already cut to the full video length.
    Returns (frame counts per segment, "copy" or "re-encode").
    """
    if not paths:
        raise ValueError("No segment files to join.")
    mode = "copy" if _same_settings(paths) else "re-encode"
    tmp_path = out_path + ".part"
    out = av.open(tmp_path, "w", format="mp4")
    try:
        # both streams must exist before the first packet is written
        if mode == "copy":
            with av.open(paths[0]) as template_container:
                out_video = out.add_stream_from_template(template_container.streams.video[0])
            out_video.time_base = Fraction(1, 90000)
        else:
            with av.open(paths[0]) as container:
                ctx = container.streams.video[0].codec_context
                width, height = ctx.width, ctx.height
            out_video = out.add_stream("libx264", rate=fps)
            out_video.width, out_video.height = width, height
            out_video.pix_fmt = "yuv420p"
            out_video.options = {"crf": str(crf), "preset": "medium"}
            out_video.codec_context.time_base = Fraction(1, fps)
        out_audio = out.add_stream("aac", rate=int(sample_rate))
        out_audio.bit_rate = audio_bitrate
        out_audio.layout = "stereo"

        if mode == "copy":
            frame_counts = _copy_video(paths, out, out_video, fps)
        else:
            frame_counts = _reencode_video(paths, out, out_video, fps, width, height)
        _write_song(out, out_audio, song, sample_rate)
    except Exception:
        out.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    out.close()
    os.replace(tmp_path, out_path)
    return frame_counts, mode


def find_segment_file(output_dir, project, number):
    """Newest saved video of one segment (1-based number), or None."""
    paths, missing = find_segment_files(output_dir, project, number)
    if number in missing or len(paths) < number - len(missing):
        return None
    return paths[-1]


def last_frame_rgb(path):
    """Last frame of a video as a uint8 numpy array [H, W, 3]."""
    last = None
    with av.open(path) as container:
        for frame in container.decode(container.streams.video[0]):
            last = frame
    if last is None:
        raise ValueError("No frames in {}".format(os.path.basename(path)))
    return last.to_ndarray(format="rgb24")
