#!/usr/bin/env python3
"""
KathaFrame Studio — Smart Sequential Video Worker (Python)
Single-key + multi-model fallback (ToS-safe), real Gemini visual matching,
accurate timed subtitles (Groq verbose_json / Gemini multimodal JSON),
optional subtitle translation, <6s cuts, 3s smart hooks, and Bengali libass rendering.
"""

import argparse
import base64
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GEMINI_MODELS = ("gemini-helium", "gemini-3.5-flash-lite")


def log(stage: str, message: str) -> None:
    print(f"[{stage.upper()}] {message}", flush=True)


def run_cmd(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def detect_audio_mime(path: Path) -> str:
    ext = path.suffix.lower()
    mapping = {
        ".mp3": "audio/mp3",
        ".mpeg": "audio/mp3",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".aac": "audio/mp4",
        ".mp4": "audio/mp4",
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".opus": "audio/ogg",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
    }
    return mapping.get(ext, "audio/mp3")


def probe_duration(file_path: Path) -> float:
    try:
        res = run_cmd([
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(file_path),
        ])
        data = json.loads(res.stdout)
        raw = float(data.get("format", {}).get("duration", 0) or 0)
        if raw <= 0:
            for s in data.get("streams", []):
                d = float(s.get("duration", 0) or 0)
                if d > 0:
                    raw = d
                    break
        return round(raw, 2) if raw > 0 else 5.0
    except Exception:
        return 5.0


def has_gemini() -> bool:
    return bool(GEMINI_API_KEY and GEMINI_API_KEY != "MY_GEMINI_API_KEY")


def call_gemini_interactions(payload: Dict[str, Any], model: str, timeout: int = 120) -> Optional[Dict[str, Any]]:
    if not has_gemini():
        return None
    body = dict(payload)
    body["model"] = model
    body["store"] = False
    resp = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={
            "x-goog-api-key": GEMINI_API_KEY,
            "Content-Type": "application/json",
            "User-Agent": "aistudio-build",
        },
        json=body,
        timeout=timeout,
    )
    if resp.ok:
        return resp.json()
    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:220]}")


def clamp_segments(raw: List[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    cursor = 0.0
    for item in raw:
        txt = str(item.get("text", "")).strip()
        if not txt:
            continue
        r_start = float(item.get("start", cursor))
        r_end = float(item.get("end", r_start + 2.0))
        start = max(cursor, min(max(0.0, duration - 0.35), r_start))
        end = max(start + 0.35, min(duration, r_end))
        cleaned.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "text": txt,
        })
        cursor = end
    if cleaned and cleaned[-1]["end"] < duration - 0.25:
        cleaned[-1]["end"] = round(duration, 2)
    return cleaned


def transcribe_timed_voiceover(audio_path: Path, duration: float, language: str) -> Tuple[str, List[Dict[str, Any]], str]:
    mime = detect_audio_mime(audio_path)
    log("transcribe", f"Detected voiceover format: {audio_path.suffix or 'unknown'} ({mime}), {duration:.2f}s")

    # 1) Optional single Groq Whisper key for exact word/segment timestamps
    if GROQ_API_KEY:
        try:
            log("ai", "Transcribing with Groq Whisper Large v3 Turbo (verbose_json timestamps)...")
            with open(audio_path, "rb") as f:
                data: Dict[str, Any] = {
                    "model": "whisper-large-v3-turbo",
                    "response_format": "verbose_json",
                }
                if language in ("bn", "en"):
                    data["language"] = language
                resp = requests.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                    files={"file": (audio_path.name, f, mime)},
                    data=data,
                    timeout=120,
                )
            if resp.ok:
                payload = resp.json()
                transcript = str(payload.get("text", "")).strip()
                raw_segs = payload.get("segments") or []
                segs = clamp_segments(raw_segs, duration)
                if transcript and segs:
                    log("ai", f"Groq returned {len(segs)} real-timed subtitle segments.")
                    return transcript, segs, "groq/whisper-large-v3-turbo"
            else:
                log("warn", f"Groq returned HTTP {resp.status_code}; falling back to Gemini.")
        except Exception as exc:
            log("warn", f"Groq transcription skipped: {type(exc).__name__}")

    # 2) Gemini multimodal audio -> exact JSON timed segments (single key + model fallback)
    if has_gemini():
        b64 = base64.b64encode(audio_path.read_bytes()).decode("utf-8")
        lang_rule = {
            "bn": "Write subtitles strictly in accurate Bengali script (বাংলা).",
            "en": "Write subtitles strictly in crisp English.",
            "bilingual": "Preserve spoken Bengali in Bengali script and spoken English in English.",
        }.get(language, "Preserve the original spoken language accurately.")

        schema = {
            "type": "object",
            "properties": {
                "transcript": {"type": "string"},
                "segments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "start": {"type": "number"},
                            "end": {"type": "number"},
                            "text": {"type": "string"},
                        },
                        "required": ["start", "end", "text"],
                    },
                },
            },
            "required": ["transcript", "segments"],
        }

        for model in GEMINI_MODELS:
            try:
                log("ai", f"Measuring exact speech timing with {model}...")
                res = call_gemini_interactions(
                    {
                        "input": [
                            {"type": "audio", "mime_type": mime, "data": b64},
                            {
                                "type": "text",
                                "text": (
                                    f"Listen carefully to this {duration:.2f}-second voiceover. {lang_rule} "
                                    f"Measure when each phrase is ACTUALLY spoken (do NOT space evenly). "
                                    f"Split into snappy CapCut-style lines (3 to 7 words each) covering 0.0 to {duration:.2f}s."
                                ),
                            },
                        ],
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema,
                        },
                    },
                    model=model,
                    timeout=120,
                )
                if res:
                    parsed = json.loads((res.get("output_text") or "{}").strip())
                    transcript = str(parsed.get("transcript", "")).strip()
                    segs = clamp_segments(parsed.get("segments") or [], duration)
                    if transcript and segs:
                        log("ai", f"{model} extracted {len(segs)} real-timed speech segments.")
                        return transcript, segs, model
            except Exception as exc:
                log("warn", f"{model} timed transcription failed: {exc}")

        # Secondary fallback: gemini-3.5-transcribe plain transcript -> aligned via Gemini
        try:
            log("ai", "Trying gemini-3.5-transcribe fallback...")
            res = call_gemini_interactions(
                {
                    "input": [
                        {"type": "audio", "mime_type": mime, "data": b64},
                        {"type": "text", "text": f"Transcribe accurately. {lang_rule} Return only the transcript."},
                    ]
                },
                model="gemini-3.5-transcribe",
                timeout=120,
            )
            text = str((res or {}).get("output_text", "")).strip()
            if text:
                words = text.split()
                step = duration / max(1, (len(words) + 4) // 5)
                raw = [
                    {"start": i * step, "end": min(duration, (i + 1) * step), "text": " ".join(words[i * 5:(i + 1) * 5])}
                    for i in range(max(1, (len(words) + 4) // 5))
                ]
                return text, clamp_segments(raw, duration), "gemini-3.5-transcribe"
        except Exception as exc:
            log("warn", f"gemini-3.5-transcribe fallback failed: {exc}")

    raise RuntimeError("Speech transcription failed: set GEMINI_API_KEY (or optional GROQ_API_KEY) in Secrets.")


def translate_segments(segments: List[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    if mode == "none" or not segments or not has_gemini():
        return segments

    instruction = {
        "bn-to-en": "Translate each Bengali subtitle segment into crisp, natural English. Keep exact array length and index order.",
        "en-to-bn": "Translate each English subtitle segment into natural, accurate Bengali script (বাংলা). Keep exact array length and index order.",
        "bilingual": "Keep each original line and append a short natural translation (Bengali↔English) separated by ' / '. Keep exact array length.",
    }.get(mode)
    if not instruction:
        return segments

    numbered = [{"index": i, "text": s["text"]} for i, s in enumerate(segments)]
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["index", "text"],
                },
            }
        },
        "required": ["items"],
    }

    for model in GEMINI_MODELS:
        try:
            log("ai", f"Translating {len(segments)} subtitle cues ({mode}) with {model}...")
            res = call_gemini_interactions(
                {
                    "input": f"{instruction}\n\nInput:\n{json.dumps(numbered, ensure_ascii=False)}",
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                },
                model=model,
                timeout=90,
            )
            if res:
                items = json.loads((res.get("output_text") or "{}").strip()).get("items") or []
                by_idx = {int(it["index"]): str(it["text"]).strip() for it in items if str(it.get("text", "")).strip()}
                translated = []
                for i, seg in enumerate(segments):
                    translated.append({
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": by_idx.get(i, seg["text"]),
                    })
                log("ai", f"Subtitle translation ({mode}) completed with {model}.")
                return translated
        except Exception as exc:
            log("warn", f"Translation failed on {model}: {exc}")

    return segments


def extract_frames(videos: List[Path], work_dir: Path, max_total: int = 16) -> List[Dict[str, Any]]:
    frames: List[Dict[str, Any]] = []
    per_video = max(2, min(6, max_total // max(1, len(videos))))
    for v_idx, video in enumerate(videos):
        dur = probe_duration(video)
        for i in range(per_video):
            if len(frames) >= max_total:
                break
            ts = max(0.2, min(max(0.25, dur - 0.2), dur * ((i + 0.5) / per_video)))
            out_jpg = work_dir / f"frame_{v_idx}_{i}.jpg"
            try:
                run_cmd([
                    "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(video),
                    "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "6", str(out_jpg),
                ])
                if out_jpg.exists():
                    frames.append({
                        "video_index": v_idx,
                        "video_name": video.name,
                        "video_duration": dur,
                        "timestamp": round(ts, 2),
                        "b64": base64.b64encode(out_jpg.read_bytes()).decode("utf-8"),
                    })
            except Exception as exc:
                log("warn", f"Frame sample skipped ({video.name} @ {ts:.1f}s): {exc}")
    log("analyze", f"Extracted {len(frames)} real keyframes across {len(videos)} video(s).")
    return frames


def analyze_frames_with_gemini(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not has_gemini() or not frames:
        return []

    blocks: List[Dict[str, Any]] = []
    for idx, f in enumerate(frames):
        blocks.append({
            "type": "text",
            "text": f"Frame #{idx} | videoIndex={f['video_index']} | file={f['video_name']} | timestamp={f['timestamp']}s",
        })
        blocks.append({"type": "image", "mime_type": "image/jpeg", "data": f["b64"]})

    blocks.append({
        "type": "text",
        "text": (
            "Inspect EVERY frame carefully. For each frameIndex return a concise factual visual description, "
            "visualEnergy (1-10 for movement, light, emotion), and hookPotential (1-10 for grabbing attention in the first 3 seconds)."
        ),
    })

    schema = {
        "type": "object",
        "properties": {
            "frames": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "frameIndex": {"type": "integer"},
                        "description": {"type": "string"},
                        "visualEnergy": {"type": "integer"},
                        "hookPotential": {"type": "integer"},
                    },
                    "required": ["frameIndex", "description", "visualEnergy", "hookPotential"],
                },
            }
        },
        "required": ["frames"],
    }

    for model in GEMINI_MODELS:
        try:
            log("ai", f"Sending {len(frames)} keyframes to {model} for real visual inspection...")
            res = call_gemini_interactions(
                {
                    "input": blocks,
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                },
                model=model,
                timeout=120,
            )
            if res:
                items = json.loads((res.get("output_text") or "{}").strip()).get("frames") or []
                analyzed = []
                for it in items:
                    fi = int(it.get("frameIndex", -1))
                    if 0 <= fi < len(frames):
                        ref = frames[fi]
                        analyzed.append({
                            "video_index": ref["video_index"],
                            "video_name": ref["video_name"],
                            "timestamp": ref["timestamp"],
                            "description": str(it.get("description", "")).strip(),
                            "visualEnergy": max(1, min(10, int(it.get("visualEnergy", 5)))),
                            "hookPotential": max(1, min(10, int(it.get("hookPotential", 5)))),
                        })
                if analyzed:
                    log("ai", f"Visual analysis complete: {len(analyzed)} scenes described by {model}.")
                    return analyzed
        except Exception as exc:
            log("warn", f"Frame analysis failed on {model}: {exc}")

    return []


def plan_voice_matched_timeline(
    videos: List[Path],
    video_durs: List[float],
    voice_dur: float,
    transcript: str,
    segments: List[Dict[str, Any]],
    analyzed_frames: List[Dict[str, Any]],
    max_clip: float,
    smart_hook: bool,
) -> List[Dict[str, Any]]:
    if has_gemini():
        scene_lines = (
            "\n".join(
                f"- videoIndex={f['video_index']} t={f['timestamp']}s energy={f['visualEnergy']} hook={f['hookPotential']}: {f['description']}"
                for f in analyzed_frames
            )
            if analyzed_frames
            else "No frame descriptions available; distribute clips smoothly."
        )
        video_lines = "\n".join(
            f"- videoIndex={i} name={v.name} duration={video_durs[i]:.2f}s"
            for i, v in enumerate(videos)
        )
        seg_lines = "\n".join(
            f"[{s['start']:.2f}s-{s['end']:.2f}s] {s['text']}"
            for s in segments
        )

        prompt = f"""You are a human senior video editor cutting a {voice_dur:.2f}s story to match the spoken voiceover.

STRICT EDITING RULES:
1. Total timeline MUST span 0.00s to {voice_dur:.2f}s with zero gaps.
2. EVERY SINGLE cut duration MUST be strictly <= {max_clip:.1f}s (always under 6 seconds!).
3. Choose videoIndex and sourceStart matching what is actually being spoken in each segment based on the Analyzed Visual Scenes below.
4. Vary video sources across consecutive cuts for natural pacing.
5. {"When no scene directly matches the spoken beat, set isHook=true, aim for ~3.0s duration, pick the highest hookPotential frame, and pick hookEffect ('zoom-in', 'zoom-out', or 'punch-contrast')." if smart_hook else "Keep natural pacing with isHook=false."}
6. Never exceed a video's actual duration when picking sourceStart.

Available Videos:
{video_lines}

Analyzed Visual Scenes:
{scene_lines}

Timed Voiceover Beats:
{seg_lines}

Full Transcript:
{transcript}"""

        schema = {
            "type": "object",
            "properties": {
                "cuts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "videoIndex": {"type": "integer"},
                            "sourceStart": {"type": "number"},
                            "duration": {"type": "number"},
                            "isHook": {"type": "boolean"},
                            "hookEffect": {"type": "string", "enum": ["zoom-in", "zoom-out", "punch-contrast", "none"]},
                            "transition": {"type": "string", "enum": ["fade", "zoom", "flash", "hard"]},
                            "reason": {"type": "string"},
                        },
                        "required": ["videoIndex", "sourceStart", "duration", "isHook", "reason"],
                    },
                }
            },
            "required": ["cuts"],
        }

        for model in GEMINI_MODELS:
            try:
                log("ai", f"Planning voice-matched cuts (< {max_clip:.1f}s) with {model}...")
                res = call_gemini_interactions(
                    {
                        "input": prompt,
                        "response_format": {
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema,
                        },
                    },
                    model=model,
                    timeout=90,
                )
                if res:
                    raw_cuts = json.loads((res.get("output_text") or "{}").strip()).get("cuts") or []
                    normalized = normalize_cuts(raw_cuts, videos, video_durs, voice_dur, max_clip, smart_hook)
                    if normalized:
                        hook_cnt = sum(1 for c in normalized if c["isHook"])
                        log("ai", f"Planned {len(normalized)} voice-matched cuts with {model} ({hook_cnt} smart 3s hooks).")
                        return normalized
            except Exception as exc:
                log("warn", f"Timeline planning failed on {model}: {exc}")

    # Deterministic fallback only if Gemini planning failed
    log("warn", "Falling back to high-energy scene rhythm planner.")
    best = sorted(analyzed_frames, key=lambda x: x["hookPotential"], reverse=True)
    cuts: List[Dict[str, Any]] = []
    cursor = 0.0
    idx = 0
    while cursor < voice_dur - 0.1:
        v_idx = best[idx % len(best)]["video_index"] if best else idx % len(videos)
        v_dur = video_durs[v_idx]
        is_hook = smart_hook and idx % 3 == 0
        dur = min(3.0 if is_hook else max_clip, max_clip, voice_dur - cursor, max(0.7, v_dur))
        pref = best[idx % len(best)]["timestamp"] if best else (idx * 2.5) % max(0.5, v_dur - dur)
        src_start = max(0.0, min(max(0.0, v_dur - dur), pref))
        cuts.append({
            "index": idx + 1,
            "videoIndex": v_idx,
            "video": videos[v_idx].name,
            "sourceStart": round(src_start, 2),
            "duration": round(dur, 2),
            "timelineStart": round(cursor, 2),
            "timelineEnd": round(cursor + dur, 2),
            "isHook": is_hook,
            "hookEffect": "zoom-in" if is_hook else "none",
            "transition": "flash" if is_hook else "fade",
            "reason": "Highest hook-energy fallback beat" if is_hook else "Fallback rhythmic clip",
        })
        cursor += dur
        idx += 1
    return cuts


def normalize_cuts(
    raw_cuts: List[Dict[str, Any]],
    videos: List[Path],
    video_durs: List[float],
    target_dur: float,
    max_clip: float,
    smart_hook: bool,
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    cursor = 0.0
    for i, rc in enumerate(raw_cuts):
        if cursor >= target_dur - 0.1:
            break
        v_idx = int(rc.get("videoIndex", i % len(videos)))
        if v_idx < 0 or v_idx >= len(videos):
            v_idx = i % len(videos)
        v_dur = video_durs[v_idx]
        remaining = target_dur - cursor
        dur = min(max_clip, max(1.0, float(rc.get("duration", 3.2))), remaining, max(0.6, v_dur))
        if remaining - dur < 0.7 and remaining <= max_clip and remaining <= v_dur:
            dur = remaining
        src_start = max(0.0, min(max(0.0, v_dur - dur), float(rc.get("sourceStart", 0))))
        is_hook = bool(rc.get("isHook", False)) and smart_hook
        result.append({
            "index": len(result) + 1,
            "videoIndex": v_idx,
            "video": videos[v_idx].name,
            "sourceStart": round(src_start, 2),
            "duration": round(dur, 2),
            "timelineStart": round(cursor, 2),
            "timelineEnd": round(cursor + dur, 2),
            "isHook": is_hook,
            "hookEffect": rc.get("hookEffect", "zoom-in") if is_hook else "none",
            "transition": rc.get("transition", "fade"),
            "reason": str(rc.get("reason", "Voice-matched cut")),
        })
        cursor += dur

    pad_i = 0
    while cursor < target_dur - 0.12:
        v_idx = pad_i % len(videos)
        v_dur = video_durs[v_idx]
        dur = min(3.0, max_clip, target_dur - cursor, max(0.6, v_dur))
        src_start = max(0.0, min(max(0.0, v_dur - dur), (pad_i * 2.1) % max(0.5, v_dur - dur)))
        result.append({
            "index": len(result) + 1,
            "videoIndex": v_idx,
            "video": videos[v_idx].name,
            "sourceStart": round(src_start, 2),
            "duration": round(dur, 2),
            "timelineStart": round(cursor, 2),
            "timelineEnd": round(cursor + dur, 2),
            "isHook": smart_hook,
            "hookEffect": "zoom-in" if smart_hook else "none",
            "transition": "fade",
            "reason": "Auto 3s retention hook fill to complete voiceover",
        })
        cursor += dur
        pad_i += 1
    return result


def contains_bengali(text: str) -> bool:
    return bool(re.search(r"[\u0980-\u09FF]", text))


def format_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int((sec - int(sec)) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def hex_to_ass(hex_color: str, alpha: str = "00") -> str:
    clean = hex_color.lstrip("#")
    if len(clean) == 6:
        r, g, b = clean[0:2], clean[2:4], clean[4:6]
        return f"&H{alpha.upper()}{b.upper()}{g.upper()}{r.upper()}"
    return f"&H{alpha.upper()}15CCFA"


def sanitize_ass_text(raw: str) -> str:
    return re.sub(r"[\{\}\r]+", "", raw).strip()


def color_grade_filter(preset: str) -> str:
    table = {
        "natural": "",
        "cinematic": "eq=contrast=1.08:saturation=0.92:brightness=-0.01,colorbalance=rs=-0.03:bs=0.04:rh=0.03:bh=-0.02",
        "warm-gold": "eq=contrast=1.06:saturation=1.10:brightness=0.01,colorbalance=rm=0.04:gm=0.01:bm=-0.05:rh=0.05:bh=-0.04",
        "moody-teal": "eq=contrast=1.12:saturation=0.88:brightness=-0.02,colorbalance=rs=-0.05:gs=0.02:bs=0.06:rh=0.04:gh=0.01:bh=-0.03",
        "vivid-reel": "eq=contrast=1.11:saturation=1.24:brightness=0.01",
        "bnw-doc": "hue=s=0,eq=contrast=1.16:brightness=-0.01",
    }
    return table.get(preset, "")


def build_ass(
    segments: List[Dict[str, Any]],
    width: int,
    height: int,
    font_name: str = "Noto Sans Bengali",
    highlight_hex: str = "#FACC15",
    animation: str = "karaoke",
    sub_enabled: bool = True,
    sub_pos: str = "bottom",
    sub_size: str = "medium",
    sub_box: str = "none",
    watermark: str = "",
) -> str:
    hl_ass = hex_to_ass(highlight_hex)
    base_size = 46 if height >= width else 40
    size_mult = {"small": 0.80, "medium": 1.0, "large": 1.18, "xl": 1.34}.get(sub_size, 1.0)
    font_size = max(24, int(base_size * size_mult))

    if sub_pos == "top":
        align = 8
        margin_v = int(height * 0.11)
    elif sub_pos == "center":
        align = 5
        margin_v = 20
    else:
        align = 2
        margin_v = int(height * 0.13)

    if sub_box == "pill":
        border_style = 3
        outline = 10
        shadow = 0
        outline_col = "&H5A0A0D14"
        back_col = "&H5A0A0D14"
    elif sub_box == "bar":
        border_style = 3
        outline = 14
        shadow = 0
        outline_col = "&H2807090F"
        back_col = "&H2807090F"
    else:
        border_style = 1
        outline = 3
        shadow = 2
        outline_col = "&H00120F0B"
        back_col = "&H80000000"

    wm_size = max(18, int(min(width, height) * 0.032))
    wm_margin = max(20, int(min(width, height) * 0.04))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: DefaultBN,{font_name},{font_size},&H00FFFFFF,{hl_ass},{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{align},36,36,{margin_v},1
Style: DefaultEN,Noto Sans,{font_size},&H00FFFFFF,{hl_ass},{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline},{shadow},{align},36,36,{margin_v},1
Style: Watermark,Noto Sans,{wm_size},&H55FFFFFF,{hl_ass},&H70000000,&H00000000,-1,0,0,0,100,100,1,0,1,2,0,9,{wm_margin},{wm_margin},{wm_margin},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: List[str] = []

    clean_wm = sanitize_ass_text(watermark).replace("\n", " ")[:40]
    if clean_wm:
        end_all = max((float(s["end"]) for s in segments), default=3600.0) + 10.0
        lines.append(f"Dialogue: 2,0:00:00.00,{format_ass_time(end_all)},Watermark,,0,0,0,,{clean_wm}")

    if sub_enabled:
        for seg in segments:
            st, en = float(seg["start"]), float(seg["end"])
            raw = sanitize_ass_text(str(seg["text"])).replace("\n", "\\N")
            if not raw:
                continue
            style_name = "DefaultBN" if contains_bengali(raw) else "DefaultEN"
            words = [w for w in raw.split() if w]
            if animation == "karaoke" and len(words) > 1:
                per_cs = max(8, int(((en - st) * 100) / len(words)))
                body = " ".join(f"{{\\kf{per_cs}}}{w}" for w in words)
                text = f"{{\\1c{hl_ass}\\2c&H00FFFFFF&}}{body}"
            elif animation == "pop":
                text = f"{{\\fscx85\\fscy85\\t(0,110,\\fscx108\\fscy108)\\t(110,200,\\fscx100\\fscy100)\\fad(50,70)}}{raw}"
            else:
                text = f"{{\\fad(120,100)}}{raw}"
            lines.append(f"Dialogue: 1,{format_ass_time(st)},{format_ass_time(en)},{style_name},,0,0,0,,{text}")

    return header + "\n".join(lines) + "\n"


def build_srt(segments: List[Dict[str, Any]]) -> str:
    return "\n".join(
        f"{i + 1}\n{format_srt_time(s['start'])} --> {format_srt_time(s['end'])}\n{s['text']}\n"
        for i, s in enumerate(segments)
    ) + "\n"


def hex_to_ffmpeg_color(hex_color: str) -> str:
    clean = hex_color.lstrip("#")
    if len(clean) == 6 and re.fullmatch(r"[0-9a-fA-F]{6}", clean):
        return f"0x{clean.upper()}"
    return "0xFACC15"


def render_job(
    video_paths: List[Path],
    audio_path: Path,
    output_dir: Path,
    max_clip: float = 5.0,
    language: str = "bn",
    translate: str = "none",
    smart_hook: bool = True,
    hook_intensity: str = "dynamic",
    pacing: str = "balanced",
    width: int = 720,
    height: int = 1280,
    font_name: str = "Noto Sans Bengali",
    highlight_hex: str = "#FACC15",
    animation: str = "karaoke",
    sub_enabled: bool = True,
    sub_pos: str = "bottom",
    sub_size: str = "medium",
    sub_box: str = "none",
    color_grade: str = "natural",
    audio_norm: bool = True,
    progress_bar: bool = True,
    watermark: str = "",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    voice_dur = probe_duration(audio_path)
    video_durs = [probe_duration(v) for v in video_paths]

    pacing_cap = {"fast": 3.2, "balanced": 5.0, "cinematic": 5.8}.get(pacing, max_clip)
    effective_max = min(5.8, max(2.0, min(max_clip, pacing_cap) if pacing == "fast" else max_clip))
    if hook_intensity == "none":
        smart_hook = False

    log("probe", f"Voiceover: {voice_dur:.2f}s | Videos: {len(video_paths)} | Output: {width}x{height} | Pacing: {pacing} (max {effective_max:.1f}s)")

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)

        # 1) Real timed transcription
        transcript, segments, stt_model = transcribe_timed_voiceover(audio_path, voice_dur, language)

        # 2) Optional subtitle translation preserving real timestamps
        final_segments = translate_segments(segments, translate)

        # 3) Real frame extraction + Gemini visual analysis
        frames = extract_frames(video_paths, work_dir, max_total=16)
        analyzed_frames = analyze_frames_with_gemini(frames)

        # 4) Voice-matched timeline planning (<6s cuts + 3s smart hooks)
        timeline = plan_voice_matched_timeline(
            video_paths,
            video_durs,
            voice_dur,
            transcript,
            final_segments,
            analyzed_frames,
            effective_max,
            smart_hook,
        )

        # 5) Write ASS & SRT subtitles (+ optional watermark)
        ass_path = output_dir / "subtitles.ass"
        srt_path = output_dir / "subtitles.srt"
        ass_path.write_text(
            build_ass(
                final_segments,
                width,
                height,
                font_name=font_name,
                highlight_hex=highlight_hex,
                animation=animation,
                sub_enabled=sub_enabled,
                sub_pos=sub_pos,
                sub_size=sub_size,
                sub_box=sub_box,
                watermark=watermark,
            ),
            encoding="utf-8",
        )
        srt_path.write_text(build_srt(final_segments), encoding="utf-8")

        # 6) Render cuts + hook motion + pro color grade + transitions
        grade_vf = color_grade_filter(color_grade)
        zoom_step = 0.0014 if hook_intensity == "subtle" else 0.0024
        seg_paths: List[Path] = []
        for i, cut in enumerate(timeline):
            src_video = video_paths[cut["videoIndex"]]
            dur = max(0.5, float(cut["duration"]))
            src_start = max(0.0, float(cut["sourceStart"]))
            seg_out = work_dir / f"seg_{i:03d}.mp4"
            filters = [
                f"scale={width}:{height}:force_original_aspect_ratio=increase",
                f"crop={width}:{height}",
                "fps=30",
                "format=yuv420p",
            ]
            if grade_vf:
                filters.append(grade_vf)
            if cut.get("isHook") and hook_intensity != "none":
                eff = cut.get("hookEffect", "zoom-in")
                if hook_intensity == "dynamic":
                    filters.append("eq=contrast=1.08:saturation=1.10")
                if eff == "zoom-out":
                    filters.append(f"zoompan=z='if(eq(on,1),1.14,max(1.0,zoom-{zoom_step}))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=30")
                else:
                    filters.append(f"zoompan=z='min(zoom+{zoom_step},1.14)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps=30")
            tr = cut.get("transition", "fade")
            if tr == "fade":
                filters.append(f"fade=t=in:st=0:d={min(0.22, dur / 4):.2f}")
            elif tr == "flash":
                filters.append("fade=t=in:st=0:d=0.14:color=white")

            log("render", f"Cut {i + 1}/{len(timeline)}: {src_video.name} [{src_start:.1f}s + {dur:.1f}s] · {cut['reason']}")
            run_cmd([
                "ffmpeg", "-y", "-ss", f"{src_start:.2f}", "-t", f"{dur:.2f}",
                "-i", str(src_video), "-vf", ",".join(filters),
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(seg_out),
            ])
            seg_paths.append(seg_out)

        concat_txt = work_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_paths), encoding="utf-8")
        merged = work_dir / "merged.mp4"
        run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(merged)])

        final_mp4 = output_dir / "output.mp4"
        escaped_ass = ass_path.resolve().as_posix().replace(":", "\\:")

        final_vf_parts: List[str] = []
        if sub_enabled or sanitize_ass_text(watermark):
            final_vf_parts.append(f"ass='{escaped_ass}'")
        if progress_bar and voice_dur > 0.5:
            bar_h = max(6, int(height * 0.007))
            bar_col = hex_to_ffmpeg_color(highlight_hex)
            final_vf_parts.append(
                f"drawbox=x=0:y=ih-{bar_h}:w=iw:h={bar_h}:color=white@0.22:t=fill"
            )
            final_vf_parts.append(
                f"drawbox=x=0:y=ih-{bar_h}:w='iw*min(1,t/{voice_dur:.2f})':h={bar_h}:color={bar_col}@0.95:t=fill"
            )

        audio_filters = ["-af", "highpass=f=70,loudnorm=I=-14:TP=-1.5:LRA=11"] if audio_norm else []
        video_filters = ["-vf", ",".join(final_vf_parts)] if final_vf_parts else []

        log(
            "render",
            f"Final pass: subs={'on' if sub_enabled else 'off'} ({font_name}, {sub_pos}, {sub_box}), grade={color_grade}, audioNorm={'on' if audio_norm else 'off'}, progressBar={'on' if progress_bar else 'off'}",
        )
        run_cmd([
            "ffmpeg", "-y", "-i", str(merged), "-i", str(audio_path),
            *video_filters,
            *audio_filters,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            str(final_mp4),
        ])

        (output_dir / "plan.json").write_text(
            json.dumps(
                {
                    "duration": voice_dur,
                    "transcriptionModel": stt_model,
                    "translation": translate,
                    "colorGrade": color_grade,
                    "pacing": pacing,
                    "hookIntensity": hook_intensity,
                    "subtitlesEnabled": sub_enabled,
                    "subtitleStyle": {"font": font_name, "highlight": highlight_hex, "animation": animation, "position": sub_pos, "size": sub_size, "box": sub_box},
                    "audioNorm": audio_norm,
                    "progressBar": progress_bar,
                    "watermark": sanitize_ass_text(watermark),
                    "transcript": transcript,
                    "subtitles": final_segments,
                    "analyzedScenes": analyzed_frames,
                    "cuts": timeline,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        log("done", f"Finished! output.mp4, subtitles.ass, subtitles.srt & plan.json saved in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KathaFrame Pro Sequential Video Worker")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--out", default="./out")
    parser.add_argument("--options-json", default="")
    parser.add_argument("--max-clip", type=float, default=5.0)
    parser.add_argument("--lang", default="bn", choices=["bn", "en", "bilingual"])
    parser.add_argument("--translate", default="none", choices=["none", "bn-to-en", "en-to-bn", "bilingual"])
    parser.add_argument("--ratio", default="9:16", choices=["9:16", "4:5", "16:9", "1:1"])
    parser.add_argument("--font", default="Noto Sans Bengali")
    parser.add_argument("--highlight", default="#FACC15")
    parser.add_argument("--animation", default="karaoke", choices=["karaoke", "pop", "fade"])
    parser.add_argument("--sub-pos", default="bottom", choices=["bottom", "center", "top"])
    parser.add_argument("--sub-size", default="medium", choices=["small", "medium", "large", "xl"])
    parser.add_argument("--sub-box", default="none", choices=["none", "pill", "bar"])
    parser.add_argument("--color-grade", default="natural", choices=["natural", "cinematic", "warm-gold", "moody-teal", "vivid-reel", "bnw-doc"])
    parser.add_argument("--pacing", default="balanced", choices=["fast", "balanced", "cinematic"])
    parser.add_argument("--hook-intensity", default="dynamic", choices=["none", "subtle", "dynamic"])
    parser.add_argument("--watermark", default="")
    parser.add_argument("--no-sub", action="store_true")
    parser.add_argument("--no-hook", action="store_true")
    parser.add_argument("--no-audio-norm", action="store_true")
    parser.add_argument("--no-progress-bar", action="store_true")
    args = parser.parse_args()

    opts: Dict[str, Any] = {}
    if args.options_json.strip():
        try:
            opts = json.loads(args.options_json)
        except Exception as exc:
            log("warn", f"Could not parse --options-json, using CLI defaults: {exc}")

    ratio = str(opts.get("ratio", args.ratio))
    if ratio not in ("9:16", "4:5", "16:9", "1:1"):
        ratio = "9:16"
    dims = {"9:16": (720, 1280), "4:5": (864, 1080), "16:9": (1280, 720), "1:1": (1080, 1080)}
    w, h = dims[ratio]

    def pick_choice(key: str, default: str, allowed: tuple) -> str:
        val = str(opts.get(key, default))
        return val if val in allowed else default

    max_clip = float(opts.get("maxClip", args.max_clip))
    hook_int = pick_choice("hookIntensity", "none" if args.no_hook else args.hook_intensity, ("none", "subtle", "dynamic"))

    render_job(
        [Path(p).resolve() for p in args.videos],
        Path(args.audio).resolve(),
        Path(args.out).resolve(),
        max_clip=min(5.8, max(2.0, max_clip)),
        language=pick_choice("language", args.lang, ("bn", "en", "bilingual")),
        translate=pick_choice("translate", args.translate, ("none", "bn-to-en", "en-to-bn", "bilingual")),
        smart_hook=hook_int != "none",
        hook_intensity=hook_int,
        pacing=pick_choice("pacing", args.pacing, ("fast", "balanced", "cinematic")),
        width=w,
        height=h,
        font_name=str(opts.get("font", args.font))[:80] or "Noto Sans Bengali",
        highlight_hex=str(opts.get("highlight", args.highlight))[:10] or "#FACC15",
        animation=pick_choice("animation", args.animation, ("karaoke", "pop", "fade")),
        sub_enabled=bool(opts.get("subEnabled", not args.no_sub)),
        sub_pos=pick_choice("subPos", args.sub_pos, ("bottom", "center", "top")),
        sub_size=pick_choice("subSize", args.sub_size, ("small", "medium", "large", "xl")),
        sub_box=pick_choice("subBox", args.sub_box, ("none", "pill", "bar")),
        color_grade=pick_choice("colorGrade", args.color_grade, ("natural", "cinematic", "warm-gold", "moody-teal", "vivid-reel", "bnw-doc")),
        audio_norm=bool(opts.get("audioNorm", not args.no_audio_norm)),
        progress_bar=bool(opts.get("progressBar", not args.no_progress_bar)),
        watermark=str(opts.get("watermark", args.watermark))[:40],
    )

