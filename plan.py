"""Segment planning for MiniMax H3 song clips. Pure Python, no torch."""

FPS = 24
MAX_FRAMES = 362   # 15.08 s, top of the model's trained range
MIN_LAST = 73      # ~3 s; a shorter leftover is merged into the previous segment


def snap_up(n):
    """Smallest valid H3 frame count (17k + 5) that is >= n."""
    n = max(5, int(n))
    return n + (5 - n % 17) % 17


def snap_down(n):
    """Largest valid H3 frame count (17k + 5) that is <= n, or 0 if n < 5."""
    n = int(n)
    if n < 5:
        return 0
    return n - ((n - 5) % 17)


def segment_frames(duration_s):
    return min(MAX_FRAMES, snap_up(round(float(duration_s) * FPS)))


def build_plan(duration_s, whole_song, final_duration_s, song_remaining_s):
    """Return the list of frame counts, one per segment.

    one clip   -> [frames(duration)]
    whole song -> full segments of `duration`, then one shorter last segment (rounded up to the grid).
                  final_duration 0 means "to the end of the song".
    """
    seg = segment_frames(duration_s)
    if not whole_song:
        return [seg]
    remaining = max(0, round(float(song_remaining_s) * FPS))
    total = round(float(final_duration_s) * FPS) if final_duration_s and final_duration_s > 0 else remaining
    total = min(total, remaining) if remaining > 0 else total
    if total < 5:
        raise ValueError("Nothing to generate: the song ends before start_time, or final_duration is too short.")
    n_full, rem = divmod(total, seg)
    frames = [seg] * n_full
    if rem > 0:
        # the last clip is rounded UP to the model grid (< 0.71 s extra): it takes a little
        # more of the song, or ends on a moment of silence when the song is over
        last = snap_up(rem)
        if n_full == 0 or last >= MIN_LAST or seg < 2 * MIN_LAST:
            frames.append(last)
        else:
            # leftover too short for its own clip: split (last full segment + leftover) in two
            combined = seg + rem
            first = min(MAX_FRAMES, snap_up(combined // 2))
            frames[-1] = first
            frames.append(snap_up(max(5, combined - first)))
    return frames


def seconds_tag(seconds):
    """Prompt time tag in the SS.mmm form the H3 prompt format uses (e.g. 09.800)."""
    return "{:06.3f}".format(max(0.0, float(seconds)))
