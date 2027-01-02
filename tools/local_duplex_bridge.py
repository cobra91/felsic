#!/usr/bin/env python3
# Copyright (c) 2026 cobra91.
# SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
# See LICENSE and NOTICE in the repository root.

"""Felsic Local Full-Duplex Voice & Multi-Model Escalation Bridge.

Implements the official MiniCPM-o 5.5 Full-Duplex WebSocket protocol
on ws://127.0.0.1:8080/backend so Felsic Studio speaks the exact same
16 kHz Float32 in / 24 kHz Float32 out + barge-in + photo/webcam protocol
whether backed by:
  - Local GPU LLM/VLM + faster-whisper (CPU int8) + Piper neural TTS
  - Remote Workstation MiniCPM-o 5.5 (just switch the WS URL in Studio)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import ctypes
import ipaddress
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import websockets

try:
    from piper_tts.voice import PiperVoice
except ImportError:
    from piper.voice import PiperVoice  # type: ignore

# faster_whisper is imported lazily inside VoiceEngine only when --stt-backend=whisper.


MAX_AUDIO_CHUNK_B64 = 1_600_000
MAX_FRAME_B64 = 2 * 1024 * 1024

WHISPER_HALLUCINATIONS = {
    "merci",
    "merci.",
    "merci beaucoup",
    "merci beaucoup.",
    "merci d'avoir regarde",
    "merci d'avoir regardé",
    "merci d'avoir regardé cette vidéo",
    "merci d'avoir regardé cette vidéo.",
    "sous-titres réalisés para la communauté d'amara.org",
    "sous-titres réalisés par la communauté d'amara.org",
    "sous-titrage société radio-canada",
    "sous-titrage st' 501",
    "thank you.",
    "thanks for watching.",
    "thanks for watching!",
    "you",
    ".",
    "...",
}

CHAT_DUPLEX_PLAIN_PROMPT = (
    "You are Felsic Live Assistant in full-duplex voice mode. "
    "Reply naturally and concisely in 1 to 3 short sentences in the user's language, without markdown symbols."
)

CHAT_DUPLEX_SYSTEM_PROMPT = """You are Felsic Voice Assistant in direct full-duplex voice & chat mode.
Reply naturally, concisely, and helpfully in the user's language (French if spoken in French).
You MUST reply with a single valid JSON object (no markdown fences):
{
  "spoken": "Clear, natural spoken answer (1-3 crisp sentences for headset playback, no markdown syntax).",
  "display": "Optional richer text/code shown in the chat transcript (or empty string to reuse spoken).",
  "escalate_brief": "Optional: set ONLY if the user asks for heavy coding/deep reasoning that should be handed to the configured Heavy Model; otherwise empty string."
}
"""


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    s = (raw or "").strip()
    if not s:
        return {}
    # Strip <think>...</think> if emitted by reasoning models
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    # Strip markdown code fences
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Scan balanced braces
    start = s.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(s[start : i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except Exception:
                            break
    return {"spoken": s[:280], "actions": []}


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(samples.size * (dst_rate / float(src_rate)))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _float32_to_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")


def _b64_to_float32(b64: str) -> np.ndarray:
    if not b64 or len(b64) > MAX_AUDIO_CHUNK_B64:
        return np.zeros(0, dtype=np.float32)
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return np.zeros(0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype=np.float32).copy()


def _validate_llm_url(url: str, cli_allowed_hosts: Optional[Set[str]] = None) -> Optional[str]:
    u = (url or "").strip()
    if not u:
        return None
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme not in ("http", "https"):
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return None
    allowed_set = cli_allowed_hosts or set()
    try:
        infos = socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError:
        return u if host in allowed_set else None
    if not infos:
        return None
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return None
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            return None
        is_cgnat = isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10")
        if not (ip.is_loopback or ip.is_private or is_cgnat) and host not in allowed_set:
            return None
    return u


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirects_blocked", headers, fp)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _join_tinyasr_words(words: List[Tuple[str, bool]]) -> str:
    out: List[str] = []
    for text, join in words:
        if not text:
            continue
        if out and not join:
            out.append(" ")
        out.append(text)
    return "".join(out).strip()


def _extract_tinyasr_word_pairs(raw_words: Any) -> List[Tuple[str, bool]]:
    pairs: List[Tuple[str, bool]] = []
    for w in raw_words or []:
        if not isinstance(w, dict):
            continue
        t = str(w.get("text") or "").strip()
        if t:
            pairs.append((t, bool(w.get("join"))))
    return pairs


def _clean_for_tts(text: str) -> str:
    t = re.sub(r"[`*_#>\[\]]+", " ", text or "")
    t = re.sub(r"https?://\S+", "le lien", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _split_sentences(text: str) -> List[str]:
    clean = _clean_for_tts(text)
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+", clean)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out or [clean]


def _call_openai_chat(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    api_key: str = "",
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout: float = 45.0,
    cli_allowed_hosts: Optional[Set[str]] = None,
) -> str:
    safe_base = _validate_llm_url(base_url, cli_allowed_hosts)
    if not safe_base:
        raise ValueError("blocked_or_invalid_llm_url")
    url = safe_base.rstrip("/")
    if not url.endswith("/v1/chat/completions"):
        if url.endswith("/v1"):
            url = url + "/chat/completions"
        else:
            url = url + "/v1/chat/completions"

    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if model:
        payload["model"] = model

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with _NO_REDIRECT_OPENER.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


class TinyAsrNativeBackend:
    """Zero-Python-ML native C-ABI wrapper around libtinyasr (TelegramMessenger/TinyASR, Apache-2.0).

    Provides incremental 16 kHz float32 streaming transcription with built-in Silero VAD + End-of-Turn (EOU),
    eliminating the 650 ms RMS silence timeout and batch Whisper lag.
    """

    def __init__(self, model_dir: str, lib_path: str = "", threads: int = 4, beam: int = 1):
        base = Path(model_dir)
        if not lib_path:
            if sys.platform.startswith("win"):
                lib_path = str(base / "tinyasr.dll")
            elif sys.platform == "darwin":
                lib_path = str(base / "libtinyasr.dylib")
            else:
                lib_path = str(base / "libtinyasr.so")
        vad_path = str(base / "silero_vad.onnx")
        tzfs = sorted(str(p) for p in base.glob("*.tzf") if p.is_file())
        if not Path(lib_path).is_file():
            raise FileNotFoundError(f"TinyASR shared library not found: {lib_path}")
        if not Path(vad_path).is_file():
            raise FileNotFoundError(f"TinyASR silero_vad.onnx not found: {vad_path}")
        if not tzfs:
            raise FileNotFoundError(f"No .tzf TinyASR models found in: {base}")

        self.lib = ctypes.CDLL(lib_path)
        self.lib.tinyasr_version.restype = ctypes.c_uint32
        self.lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.tinyasr_load_file.restype = ctypes.c_void_p
        self.lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        self.lib.tinyasr_free.restype = None
        self.lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        self.lib.tinyasr_lang_count.restype = ctypes.c_uint32
        self.lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.tinyasr_lang.restype = ctypes.c_char_p
        self.lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self.lib.tinyasr_set_threads.restype = None
        self.lib.tinyasr_session_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.tinyasr_session_new.restype = ctypes.c_void_p
        self.lib.tinyasr_session_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        self.lib.tinyasr_session_push.restype = ctypes.c_char_p
        self.lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        self.lib.tinyasr_session_finish.restype = ctypes.c_char_p
        self.lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
        self.lib.tinyasr_session_free.restype = None

        self.beam = max(0, int(beam))
        self.models: List[Tuple[int, List[str]]] = []
        err = ctypes.create_string_buffer(512)
        try:
            for mp in tzfs:
                mh = self.lib.tinyasr_load_file(mp.encode("utf-8"), vad_path.encode("utf-8"), err, len(err))
                if not mh:
                    raise RuntimeError(f"tinyasr_load_file failed for {mp}: {err.value.decode('utf-8', 'replace')}")
                self.lib.tinyasr_set_threads(mh, max(1, int(threads)))
                cnt = int(self.lib.tinyasr_lang_count(mh))
                langs: List[str] = []
                for i in range(cnt):
                    raw_lang = self.lib.tinyasr_lang(mh, i)
                    if raw_lang:
                        code = raw_lang.decode("utf-8", "replace").strip()
                        if code:
                            langs.append(code)
                if not langs:
                    self.lib.tinyasr_free(mh)
                    raise RuntimeError(f"TinyASR model exposes zero languages: {mp}")
                self.models.append((mh, langs))
        except Exception:
            self.close()
            raise
        if not self.models:
            raise RuntimeError(f"No usable TinyASR models loaded from: {base}")
        self.api_version = int(self.lib.tinyasr_version())

    def close(self) -> None:
        models = getattr(self, "models", None)
        lib = getattr(self, "lib", None)
        if models and lib:
            for mh, _ in models:
                if mh:
                    try:
                        lib.tinyasr_free(mh)
                    except Exception:
                        pass
            models.clear()

    def __del__(self) -> None:
        self.close()

    def resolve_model(self, language: str) -> Tuple[int, str]:
        req = (language or "").strip().lower()
        for mh, langs in self.models:
            for l in langs:
                if l.lower() == req:
                    return mh, l
        if req:
            for mh, langs in self.models:
                for l in langs:
                    if l.lower().startswith(req + "-"):
                        return mh, l
            base = req.split("-", 1)[0]
            for mh, langs in self.models:
                for l in langs:
                    if l.lower() == base:
                        return mh, l
        return self.models[0][0], self.models[0][1][0]

    def new_session(self, language: str) -> Tuple[int, str]:
        mh, exact_lang = self.resolve_model(language)
        err = ctypes.create_string_buffer(512)
        sess = self.lib.tinyasr_session_new(mh, exact_lang.encode("utf-8"), None, self.beam, 0, err, len(err))
        if not sess:
            raise RuntimeError(f"tinyasr_session_new failed ({exact_lang}): {err.value.decode('utf-8', 'replace')}")
        return int(sess), exact_lang

    def push_session(self, sess: int, pcm: np.ndarray) -> List[Dict[str, Any]]:
        if not sess or pcm.size == 0:
            return []
        clean = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.ascontiguousarray(np.clip(clean, -1.0, 1.0), dtype=np.float32)
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        raw = self.lib.tinyasr_session_push(sess, ptr, arr.size)
        if not raw:
            return []
        try:
            ev = json.loads(raw.decode("utf-8", "replace"))
            return ev if isinstance(ev, list) else []
        except Exception:
            return []

    def finish_session(self, sess: int) -> List[Dict[str, Any]]:
        if not sess:
            return []
        raw = self.lib.tinyasr_session_finish(sess)
        if not raw:
            return []
        try:
            ev = json.loads(raw.decode("utf-8", "replace"))
            return ev if isinstance(ev, list) else []
        except Exception:
            return []

    def free_session(self, sess: int) -> None:
        if sess:
            self.lib.tinyasr_session_free(sess)


class VoiceEngine:
    def __init__(
        self,
        whisper_model: str,
        piper_onnx: str,
        device: str,
        compute_type: str,
        stt_backend: str = "whisper",
        tinyasr_dir: str = "",
        tinyasr_lib: str = "",
        tinyasr_threads: int = 4,
    ):
        self.stt_lock = threading.Lock()
        self.tts_lock = threading.Lock()
        self.stt_backend = (stt_backend or "whisper").strip().lower()
        self.stt: Any = None
        self.tinyasr: Optional[TinyAsrNativeBackend] = None

        t0 = time.perf_counter()
        if self.stt_backend == "tinyasr":
            print(f"[felsic-voice] Loading native TinyASR from '{tinyasr_dir}' (threads={tinyasr_threads})...", flush=True)
            self.tinyasr = TinyAsrNativeBackend(tinyasr_dir, tinyasr_lib, threads=tinyasr_threads, beam=1)
            langs = [l for _, ls in self.tinyasr.models for l in ls]
            print(
                f"[felsic-voice] TinyASR v{self.tinyasr.api_version} ready in {(time.perf_counter() - t0):.2f}s (langs={langs})",
                flush=True,
            )
        else:
            from faster_whisper import WhisperModel

            print(f"[felsic-voice] Loading faster-whisper '{whisper_model}' ({device}/{compute_type})...", flush=True)
            self.stt = WhisperModel(whisper_model, device=device, compute_type=compute_type)
            print(f"[felsic-voice] Whisper ready in {(time.perf_counter() - t0):.2f}s", flush=True)

        t1 = time.perf_counter()
        self.tts: Optional[PiperVoice] = None
        if piper_onnx and Path(piper_onnx).is_file():
            print(f"[felsic-voice] Loading Piper TTS '{piper_onnx}'...", flush=True)
            self.tts = PiperVoice.load(piper_onnx)
            print(f"[felsic-voice] Piper TTS ready in {(time.perf_counter() - t1):.2f}s", flush=True)
        else:
            print(f"[felsic-voice] WARNING: Piper model not found at {piper_onnx}; TTS audio disabled.", flush=True)

    def transcribe(self, audio_f32_16k: np.ndarray, language: Optional[str] = "fr") -> str:
        if audio_f32_16k.size < 3200:
            return ""
        clean = np.nan_to_num(audio_f32_16k, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.ascontiguousarray(np.clip(clean, -1.0, 1.0), dtype=np.float32)
        if self.tinyasr is not None:
            sess, _ = self.tinyasr.new_session(language or "fr")
            try:
                evs = self.tinyasr.push_session(sess, arr) + self.tinyasr.finish_session(sess)
            finally:
                self.tinyasr.free_session(sess)
            words: List[Tuple[str, bool]] = []
            for ev in evs:
                if ev.get("type") in ("commit", "replace"):
                    if ev.get("type") == "replace":
                        words.clear()
                    words.extend(_extract_tinyasr_word_pairs(ev.get("words")))
            return _join_tinyasr_words(words)

        lang_arg = None if (not language or language == "auto") else language
        with self.stt_lock:
            segs, _ = self.stt.transcribe(
                arr,
                language=lang_arg,
                vad_filter=True,
                beam_size=1,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segs).strip()
        low = text.lower().strip()
        if low in WHISPER_HALLUCINATIONS or len(low) <= 1:
            return ""
        return text

    def synthesize_24k(self, text: str) -> np.ndarray:
        if not self.tts:
            return np.zeros(0, dtype=np.float32)
        clean = _clean_for_tts(text)
        if not clean:
            return np.zeros(0, dtype=np.float32)
        parts: List[np.ndarray] = []
        sr = 22050
        with self.tts_lock:
            for ch in self.tts.synthesize(clean):
                sr = int(getattr(ch, "sample_rate", 22050) or 22050)
                arr = getattr(ch, "audio_float_array", None)
                if arr is not None and len(arr) > 0:
                    parts.append(np.asarray(arr, dtype=np.float32))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        full = np.concatenate(parts)
        return _resample_linear(full, sr, 24000)


class DuplexSession:
    def __init__(self, ws: Any, engine: VoiceEngine, defaults: Dict[str, Any]):
        self.ws = ws
        self.engine = engine
        self.session_id = f"felsic_dup_{int(time.time() * 1000)}"
        self.unit_index = 0

        self.fast_url: str = defaults["fast_url"]
        self.fast_model: str = defaults["fast_model"]
        self.fast_api_key: str = os.environ.get("FELSIC_FAST_API_KEY", "").strip()
        self.fast_vision: bool = False

        self.heavy_url: str = defaults["heavy_url"]
        self.heavy_model: str = defaults["heavy_model"]
        self.heavy_api_key: str = os.environ.get("FELSIC_HEAVY_API_KEY", "").strip()
        self.heavy_vision: bool = False

        self.language: str = defaults["language"]
        self.cli_allowed_hosts: Set[str] = set(defaults.get("cli_allowed_hosts") or set())
        self.use_tts: bool = True
        self.chat_only: bool = False

        # Audio / VAD buffers
        self.in_speech = False
        self.speech_chunks: List[np.ndarray] = []
        self.speech_samples = 0
        self.silence_ms = 0.0
        self.noise_floor = 0.008
        self.pre_roll: List[np.ndarray] = []

        # Webcam / photo visual context
        self.latest_frame_b64: str = ""
        self.latest_frame_mime: str = "image/jpeg"
        self.has_explicit_photo: bool = False

        # Conversation history
        self.history: List[Dict[str, str]] = []

        # Turn / STT / barge-in sync
        self.turn_task: Optional[asyncio.Task] = None
        self.stt_task: Optional[asyncio.Task] = None
        self.stt_seq: int = 0
        self.cancel_event = asyncio.Event()
        self.ai_speaking = False
        self.send_lock = asyncio.Lock()

        # Optional native TinyASR streaming session state
        self.tinyasr_sess: int = 0
        self.tinyasr_lang: str = ""
        self.tinyasr_req_lang: str = ""
        self.tinyasr_turn_words: List[Tuple[str, bool]] = []
        self.tinyasr_partial_words: List[Tuple[str, bool]] = []
        self.tinyasr_has_speech: bool = False
        self.tinyasr_silence_ms: float = 0.0
        self.tinyasr_lock = threading.Lock()

    def _close_tinyasr_session(self) -> None:
        if self.engine.tinyasr is None:
            return
        with self.tinyasr_lock:
            if self.tinyasr_sess:
                self.engine.tinyasr.free_session(self.tinyasr_sess)
                self.tinyasr_sess = 0
                self.tinyasr_lang = ""
                self.tinyasr_req_lang = ""
                self.tinyasr_turn_words.clear()
                self.tinyasr_partial_words.clear()
                self.tinyasr_has_speech = False
                self.tinyasr_silence_ms = 0.0

    def _push_tinyasr_chunk(self, pcm: np.ndarray, is_speech_rms: bool, chunk_ms: float) -> Tuple[str, str, bool]:
        assert self.engine.tinyasr is not None
        with self.tinyasr_lock:
            req_lang = (self.language or "fr").strip().lower()
            if not self.tinyasr_sess or req_lang != self.tinyasr_req_lang:
                if self.tinyasr_sess:
                    self.engine.tinyasr.free_session(self.tinyasr_sess)
                    self.tinyasr_sess = 0
                self.tinyasr_sess, self.tinyasr_lang = self.engine.tinyasr.new_session(req_lang)
                self.tinyasr_req_lang = req_lang
                self.tinyasr_turn_words.clear()
                self.tinyasr_partial_words.clear()
                self.tinyasr_has_speech = False
                self.tinyasr_silence_ms = 0.0

            def _apply_evs(evs: List[Dict[str, Any]]) -> bool:
                fired_eou = False
                for ev in evs:
                    et = ev.get("type")
                    if et == "commit":
                        self.tinyasr_turn_words.extend(_extract_tinyasr_word_pairs(ev.get("words")))
                        self.tinyasr_partial_words.clear()
                    elif et == "replace":
                        self.tinyasr_turn_words = _extract_tinyasr_word_pairs(ev.get("words"))
                        self.tinyasr_partial_words.clear()
                    elif et == "partial":
                        pw: List[Tuple[str, bool]] = []
                        for grp in ("open", "tail"):
                            pw.extend(_extract_tinyasr_word_pairs(ev.get(grp)))
                        self.tinyasr_partial_words = pw
                    elif et == "eou":
                        if float(ev.get("p") or 0.0) > 0.5:
                            fired_eou = True
                return fired_eou

            eou = _apply_evs(self.engine.tinyasr.push_session(self.tinyasr_sess, pcm))
            has_text = bool(self.tinyasr_turn_words or self.tinyasr_partial_words)
            if is_speech_rms:
                self.tinyasr_has_speech = True
                self.tinyasr_silence_ms = 0.0
            else:
                if has_text:
                    self.tinyasr_has_speech = True
                if self.tinyasr_has_speech:
                    self.tinyasr_silence_ms += chunk_ms

            # Reset brief non-speech RMS spikes so adaptive noise_floor tracking never freezes
            if not eou and self.tinyasr_has_speech and not has_text and self.tinyasr_silence_ms >= 650.0:
                self.tinyasr_has_speech = False
                self.tinyasr_silence_ms = 0.0

            # Flush and reset native session on EOU (or 650 ms pause fallback) so no tail words bleed into next turn
            should_flush = (eou and has_text) or (
                not eou and self.tinyasr_has_speech and has_text and self.tinyasr_silence_ms >= 650.0
            )
            if should_flush:
                _apply_evs(self.engine.tinyasr.finish_session(self.tinyasr_sess))
                self.engine.tinyasr.free_session(self.tinyasr_sess)
                self.tinyasr_sess = 0
                eou = True

            partial_text = _join_tinyasr_words(self.tinyasr_turn_words + self.tinyasr_partial_words)
            final_text = ""
            if eou:
                final_text = partial_text
                self.tinyasr_turn_words.clear()
                self.tinyasr_partial_words.clear()
                self.tinyasr_has_speech = False
                self.tinyasr_silence_ms = 0.0
            return partial_text, final_text, eou

    async def send_json(self, obj: Dict[str, Any]) -> None:
        async with self.send_lock:
            try:
                await self.ws.send(json.dumps(obj))
            except Exception:
                pass

    def apply_bridge_cfg(self, cfg: Dict[str, Any]) -> None:
        if not isinstance(cfg, dict):
            return
        if cfg.get("fast_url"):
            safe = _validate_llm_url(str(cfg["fast_url"]), self.cli_allowed_hosts)
            if safe:
                self.fast_url = safe
        if "fast_model" in cfg:
            self.fast_model = str(cfg.get("fast_model") or "").strip()
        if "fast_api_key" in cfg:
            self.fast_api_key = str(cfg.get("fast_api_key") or "").strip()
        if "fast_vision" in cfg:
            self.fast_vision = bool(cfg.get("fast_vision"))
        if "heavy_url" in cfg:
            raw_h = str(cfg.get("heavy_url") or "").strip()
            if not raw_h:
                self.heavy_url = ""
            else:
                safe_h = _validate_llm_url(raw_h, self.cli_allowed_hosts)
                if safe_h:
                    self.heavy_url = safe_h
        if "heavy_model" in cfg:
            self.heavy_model = str(cfg.get("heavy_model") or "").strip()
        if "heavy_api_key" in cfg:
            self.heavy_api_key = str(cfg.get("heavy_api_key") or "").strip()
        if "heavy_vision" in cfg:
            self.heavy_vision = bool(cfg.get("heavy_vision"))
        if cfg.get("language"):
            self.language = str(cfg["language"]).strip()
        if "chat_only" in cfg:
            self.chat_only = bool(cfg.get("chat_only"))

    def _localized_phrase(self, key: str) -> str:
        lang = (self.language or "en").strip().lower()[:2]
        phrases = {
            "endpoint_unreachable": {
                "fr": "Je n'arrive pas à joindre le modèle. Vérifie l'endpoint configuré.",
                "es": "No puedo conectar con el modelo. Comprueba el endpoint configurado.",
                "en": "I could not reach the model. Please check the configured endpoint.",
            },
            "escalation_done": {
                "fr": "Le modèle avancé a terminé. La réponse détaillée est affichée dans le chat.",
                "es": "El modelo avanzado ha terminado. La respuesta detallada está en el chat.",
                "en": "The advanced model has finished. The detailed answer is shown in the chat.",
            },
        }
        table = phrases.get(key, {})
        return table.get(lang, table.get("en", ""))

    async def interrupt_active_turn(self, reason: str = "listen", cancel_stt: bool = True) -> None:
        self.cancel_event.set()
        if cancel_stt and reason in ("disconnect", "close", "new_turn"):
            self.stt_seq += 1
            stt_t = self.stt_task
            if stt_t and not stt_t.done():
                stt_t.cancel()
                try:
                    await stt_t
                except asyncio.CancelledError:
                    if not stt_t.done():
                        raise
                except Exception:
                    pass
                self.stt_task = None
        turn_t = self.turn_task
        if turn_t and not turn_t.done():
            turn_t.cancel()
            try:
                await turn_t
            except asyncio.CancelledError:
                if not turn_t.done():
                    raise
            except Exception:
                pass
        self.turn_task = None
        was_speaking = self.ai_speaking
        self.ai_speaking = False
        if was_speaking or reason == "listen":
            await self.send_json({"type": "response.spoken.end", "reason": "listen"})

    async def speak_text(self, text: str) -> None:
        clean = _clean_for_tts(text)
        if not clean or self.cancel_event.is_set():
            return
        self.ai_speaking = True
        sentences = _split_sentences(clean)
        loop = asyncio.get_running_loop()
        for idx, sent in enumerate(sentences):
            if self.cancel_event.is_set():
                break
            text_piece = ("" if idx == 0 else " ") + sent
            if not self.use_tts or not self.engine.tts:
                await self.send_json(
                    {
                        "type": "response.spoken.delta",
                        "steps": [{"kind": "text", "text": text_piece}],
                    }
                )
                continue

            pcm24k = await loop.run_in_executor(None, self.engine.synthesize_24k, sent)
            if self.cancel_event.is_set():
                break
            if pcm24k.size == 0:
                await self.send_json(
                    {
                        "type": "response.spoken.delta",
                        "steps": [{"kind": "text", "text": text_piece}],
                    }
                )
                continue

            # Stream in 200ms chunks (4800 samples @ 24kHz) for instant barge-in
            chunk_samples = 4800
            first_chunk = True
            for off in range(0, pcm24k.size, chunk_samples):
                if self.cancel_event.is_set():
                    break
                sl = pcm24k[off : off + chunk_samples]
                ev: Dict[str, Any] = {
                    "type": "response.spoken.delta",
                    "sample_rate": 24000,
                    "audio": _float32_to_b64(sl),
                }
                if first_chunk:
                    ev["steps"] = [{"kind": "text", "text": text_piece}]
                    first_chunk = False
                await self.send_json(ev)
                await asyncio.sleep(0.015)

        if not self.cancel_event.is_set():
            self.ai_speaking = False
            await self.send_json({"type": "response.spoken.end", "reason": "turn_eos"})

    def _store_frame(self, raw_frame: str, explicit: bool = False) -> None:
        s = (raw_frame or "").strip()
        mime = "image/jpeg"
        if s.startswith("data:image/"):
            semi = s.find(";base64,")
            if semi > 5:
                mime = s[5:semi]
                s = s[semi + 8 :]
        if s and len(s) <= MAX_FRAME_B64:
            self.latest_frame_b64 = s
            self.latest_frame_mime = mime if mime in ("image/jpeg", "image/png", "image/webp") else "image/jpeg"
            self.has_explicit_photo = explicit

    async def process_user_utterance(self, user_text: str) -> None:
        self.cancel_event.clear()
        t0 = time.perf_counter()
        await self.send_json({"type": "response.user.transcript", "text": user_text})

        attach_img = bool(self.latest_frame_b64)
        use_json_schema = bool(self.heavy_url)
        messages: List[Dict[str, Any]] = []
        # Many compact VLMs (SmolVLM, Gemma-VLM) misalign image tokens when a separate system turn precedes image_url.
        if use_json_schema:
            messages.append({"role": "system", "content": CHAT_DUPLEX_SYSTEM_PROMPT})
        elif not attach_img:
            messages.append({"role": "system", "content": CHAT_DUPLEX_PLAIN_PROMPT})
        for h in self.history[-8:]:
            messages.append(h)
        if attach_img:
            data_url = f"data:{self.latest_frame_mime};base64,{self.latest_frame_b64}"
            user_payload: Any = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        else:
            user_payload = user_text
        messages.append({"role": "user", "content": user_payload})
        if self.has_explicit_photo:
            self.has_explicit_photo = False
            self.latest_frame_b64 = ""
        loop = asyncio.get_running_loop()
        try:
            raw = await loop.run_in_executor(
                None,
                _call_openai_chat,
                self.fast_url,
                self.fast_model,
                messages,
                self.fast_api_key,
                600,
                0.35,
                35.0,
                self.cli_allowed_hosts,
            )
        except Exception as exc:
            # Graceful fallback if the local fast model is text-only (no mmproj)
            if attach_img:
                try:
                    messages[-1] = {
                        "role": "user",
                        "content": f"{user_text}\n[Note: the user also attached a photo, shared screen, or live camera frame, but this local model endpoint does not accept image inputs.]",
                    }
                    raw = await loop.run_in_executor(
                        None,
                        _call_openai_chat,
                        self.fast_url,
                        self.fast_model,
                        messages,
                        self.fast_api_key,
                        600,
                        0.35,
                        35.0,
                        self.cli_allowed_hosts,
                    )
                except Exception as exc2:
                    await self.speak_text(self._localized_phrase("endpoint_unreachable"))
                    await self.send_json({"type": "response.unit.metrics", "metrics": {"error": str(exc2)}})
                    return
            else:
                await self.speak_text(self._localized_phrase("endpoint_unreachable"))
                await self.send_json({"type": "response.unit.metrics", "metrics": {"error": str(exc)}})
                return

        if self.cancel_event.is_set():
            return

        gen_ms = int((time.perf_counter() - t0) * 1000)
        cleaned_raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
        parsed = _extract_json_obj(cleaned_raw) if use_json_schema else {}
        spoken = str(parsed.get("spoken") or cleaned_raw).strip()
        display = str(parsed.get("display") or spoken).strip()
        esc_brief = str(parsed.get("escalate_brief") or "").strip()

        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": display})
        if len(self.history) > 16:
            self.history = self.history[-16:]

        await self.send_json(
            {
                "type": "response.unit.metrics",
                "unit_index": self.unit_index,
                "metrics": {"prefill_ms": 0, "generate_ms": gen_ms, "kv_cache_length": len(self.history)},
            }
        )
        if display and display != spoken:
            await self.send_json({"type": "response.chat.display", "text": display})
        if spoken:
            await self.speak_text(spoken)

        if esc_brief and self.heavy_url and not self.cancel_event.is_set():
            await self.send_json(
                {
                    "type": "response.escalation.start",
                    "goal": user_text[:80],
                    "model": self.heavy_model or self.heavy_url,
                    "separate_endpoint": True,
                }
            )
            try:
                heavy_raw = await loop.run_in_executor(
                    None,
                    _call_openai_chat,
                    self.heavy_url,
                    self.heavy_model,
                    [
                        {"role": "system", "content": "Answer clearly and thoroughly in the user's language."},
                        {"role": "user", "content": esc_brief},
                    ],
                    self.heavy_api_key,
                    1400,
                    0.2,
                    90.0,
                    self.cli_allowed_hosts,
                )
                if not self.cancel_event.is_set() and heavy_raw:
                    clean_heavy = re.sub(r"<think>.*?</think>", "", heavy_raw, flags=re.S | re.I).strip() or heavy_raw
                    await self.send_json({"type": "response.chat.display", "text": clean_heavy})
                    await self.send_json({"type": "response.escalation.done", "ok": True, "model": self.heavy_model or self.heavy_url, "action_count": 0})
                    await self.speak_text(self._localized_phrase("escalation_done"))
            except Exception as exc:
                await self.send_json({"type": "response.escalation.done", "ok": False, "error": str(exc)})

    async def _transcribe_and_dispatch(self, utterance: np.ndarray, seq: int) -> None:
        loop = asyncio.get_running_loop()
        try:
            text = await loop.run_in_executor(None, self.engine.transcribe, utterance, self.language)
        except Exception:
            return
        if seq != self.stt_seq:
            return
        if text:
            await self.interrupt_active_turn("new_turn", cancel_stt=False)
            if seq != self.stt_seq:
                return
            self.turn_task = asyncio.create_task(self.process_user_utterance(text))

    async def handle_audio_unit(self, inp: Dict[str, Any]) -> None:
        self.unit_index += 1
        t0 = time.perf_counter()

        # Store explicit photo BEFORE video_frames so exact MIME & single-turn clearing are preserved
        if isinstance(inp.get("image"), str) and inp["image"].strip():
            self._store_frame(inp["image"], explicit=True)
        else:
            vframes = inp.get("video_frames")
            if isinstance(vframes, list) and vframes and isinstance(vframes[-1], str):
                self._store_frame(vframes[-1], explicit=False)
            elif inp.get("clear_frame"):
                self.latest_frame_b64 = ""
                self.has_explicit_photo = False

        # Optional typed text turn injected while live duplex is running (with optional photo/screen/camera frame)
        injected_text = str(inp.get("text") or "").strip()
        if injected_text:
            await self.interrupt_active_turn("new_turn")
            self.turn_task = asyncio.create_task(self.process_user_utterance(injected_text))
        elif inp.get("force_listen"):
            # Explicit barge-in request from UI (Interrupt button or client VAD)
            await self.interrupt_active_turn("listen")

        pcm = _b64_to_float32(str(inp.get("audio") or ""))
        try:
            sr = int(inp.get("sample_rate") or 16000)
        except (TypeError, ValueError):
            sr = 16000
        if sr < 8000 or sr > 96000:
            sr = 16000
        # Cap incoming unit duration at 5 seconds to prevent memory abuse
        if pcm.size > sr * 5:
            pcm = pcm[: sr * 5]
        if sr != 16000 and pcm.size > 0:
            pcm = _resample_linear(pcm, sr, 16000)

        if pcm.size > 0:
            pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
            rms = float(np.sqrt(np.mean(pcm * pcm)))
            chunk_ms = (pcm.size / 16000.0) * 1000.0

            # Adaptive noise floor tracking when idle
            if not self.in_speech and not self.tinyasr_has_speech and not self.ai_speaking:
                self.noise_floor = 0.92 * self.noise_floor + 0.08 * min(rms, 0.03)
            speech_thresh = max(0.016, self.noise_floor * 2.6)

            # Server-side barge-in safety net if user speaks clearly over AI
            if self.ai_speaking and rms > max(0.042, speech_thresh * 1.8):
                await self.interrupt_active_turn("listen")

            if self.engine.tinyasr is not None:
                # Native streaming TinyASR: live partial + instant EOU dispatch (with 650 ms pause fallback)!
                loop = asyncio.get_running_loop()
                partial_text, final_text, eou = await loop.run_in_executor(
                    None, self._push_tinyasr_chunk, pcm, rms >= speech_thresh, chunk_ms
                )
                if partial_text and not eou:
                    await self.send_json({"type": "response.user.partial", "text": partial_text})
                if eou and final_text:
                    await self.interrupt_active_turn("new_turn", cancel_stt=False)
                    self.turn_task = asyncio.create_task(self.process_user_utterance(final_text))
            else:
                if rms >= speech_thresh:
                    if not self.in_speech:
                        self.in_speech = True
                        self.speech_chunks = list(self.pre_roll)
                        self.speech_samples = sum(c.size for c in self.speech_chunks)
                        self.silence_ms = 0.0
                    self.speech_chunks.append(pcm)
                    self.speech_samples += pcm.size
                    self.silence_ms = 0.0
                else:
                    if self.in_speech:
                        self.speech_chunks.append(pcm)
                        self.speech_samples += pcm.size
                        self.silence_ms += chunk_ms
                    else:
                        self.pre_roll.append(pcm)
                        if len(self.pre_roll) > 2:
                            self.pre_roll.pop(0)

                # End-of-utterance detection (~650ms pause or >12s continuous speech)
                if self.in_speech and (self.silence_ms >= 650.0 or self.speech_samples >= 16000 * 12):
                    utterance = np.concatenate(self.speech_chunks) if self.speech_chunks else np.zeros(0, dtype=np.float32)
                    self.in_speech = False
                    self.speech_chunks = []
                    self.speech_samples = 0
                    self.silence_ms = 0.0

                    if utterance.size >= 4000:
                        # Cancel any superseded STT task and guard dispatch with a monotonic seq
                        if self.stt_task and not self.stt_task.done():
                            self.stt_task.cancel()
                        self.stt_seq += 1
                        seq = self.stt_seq
                        self.stt_task = asyncio.create_task(self._transcribe_and_dispatch(utterance, seq))

        dt_ms = int((time.perf_counter() - t0) * 1000)
        committed: Dict[str, Any] = {
            "type": "response.unit.committed",
            "unit_index": self.unit_index,
            "elapsed_ms": dt_ms,
        }
        if isinstance(inp.get("input_id"), str) and inp["input_id"]:
            committed["input_id"] = inp["input_id"]
        await self.send_json(committed)

    async def handle_message(self, raw: str) -> bool:
        try:
            ev = json.loads(raw)
        except Exception:
            return True
        etype = str(ev.get("type") or "")

        if etype == "session.init":
            payload = ev.get("payload") or {}
            self.use_tts = bool(payload.get("use_tts", True))
            self.apply_bridge_cfg(payload.get("felsic_bridge") or {})
            await self.send_json(
                {
                    "type": "session.created",
                    "session_id": self.session_id,
                    "model_family": "felsic-local-duplex",
                    "fast_url": self.fast_url,
                    "heavy_url": self.heavy_url,
                    "tts_ready": self.engine.tts is not None,
                }
            )
            return True

        if etype == "session.update_config":
            self.apply_bridge_cfg(ev.get("payload") or {})
            return True

        if etype == "input.append":
            await self.handle_audio_unit(ev.get("input") or {})
            return True

        if etype == "input.text":
            txt = str(ev.get("text") or "").strip()
            vf = ev.get("video_frame")
            if isinstance(vf, str) and vf.strip():
                self._store_frame(vf, explicit=True)
            if txt:
                await self.interrupt_active_turn("new_turn")
                self.turn_task = asyncio.create_task(self.process_user_utterance(txt))
            return True

        if etype in ("input.interrupt", "output_audio_buffer.clear", "response.cancel"):
            await self.interrupt_active_turn("listen")
            return True

        if etype == "session.close":
            await self.interrupt_active_turn("close")
            await self.send_json({"type": "session.closed", "reason": "client_close"})
            return False

        return True


def _origin_allowed(origin: Optional[str], allowed_ports: Set[int], allow_no_origin: bool = False) -> bool:
    if not origin:
        return allow_no_origin
    if origin in ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"):
        return True
    parsed = urllib.parse.urlparse(origin)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost"):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        port = 443 if parsed.scheme == "https" else 80
    return port in allowed_ports


async def run_server(args: argparse.Namespace) -> None:
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Refusing to bind local duplex bridge to non-loopback interface.")

    allowed_ports: Set[int] = set()
    for part in str(args.allowed_origin_ports).split(","):
        p = part.strip()
        if p.isdigit():
            pv = int(p)
            if 1 <= pv <= 65535:
                allowed_ports.add(pv)
    if not allowed_ports:
        allowed_ports = {8090}

    cli_allowed_hosts: Set[str] = set()
    for u in (args.fast_url, args.heavy_url):
        if u:
            h = (urllib.parse.urlparse(u).hostname or "").strip().lower()
            if h:
                cli_allowed_hosts.add(h)

    stt_backend = args.stt_backend
    if stt_backend == "auto":
        tdir = Path(args.tinyasr_dir) if args.tinyasr_dir else None
        lib_name = "tinyasr.dll" if sys.platform.startswith("win") else ("libtinyasr.dylib" if sys.platform == "darwin" else "libtinyasr.so")
        lib_cand = Path(args.tinyasr_lib) if args.tinyasr_lib else (tdir / lib_name if tdir else None)
        tinyasr_complete = bool(
            tdir and tdir.is_dir() and lib_cand and lib_cand.is_file()
            and (tdir / "silero_vad.onnx").is_file() and any(tdir.glob("*.tzf"))
        )
        stt_backend = "tinyasr" if tinyasr_complete else "whisper"

    engine = VoiceEngine(
        whisper_model=args.whisper_model,
        piper_onnx=args.piper_model,
        device=args.whisper_device,
        compute_type=args.whisper_compute,
        stt_backend=stt_backend,
        tinyasr_dir=args.tinyasr_dir,
        tinyasr_lib=args.tinyasr_lib,
        tinyasr_threads=args.tinyasr_threads,
    )
    defaults = {
        "fast_url": args.fast_url,
        "fast_model": args.fast_model,
        "heavy_url": args.heavy_url,
        "heavy_model": args.heavy_model,
        "language": args.language,
        "cli_allowed_hosts": cli_allowed_hosts,
    }

    async def ws_handler(websocket: Any, _path: Any = None) -> None:
        origin = None
        if hasattr(websocket, "request") and websocket.request is not None:
            origin = websocket.request.headers.get("Origin")
        elif hasattr(websocket, "request_headers"):
            origin = websocket.request_headers.get("Origin")
        if not _origin_allowed(origin, allowed_ports, args.allow_no_origin):
            await websocket.close(code=1008, reason="forbidden_origin")
            return

        sess = DuplexSession(websocket, engine, defaults)
        try:
            async for raw in websocket:
                if not isinstance(raw, str):
                    continue
                keep_open = await sess.handle_message(raw)
                if not keep_open:
                    break
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            sess._close_tinyasr_session()
            await sess.interrupt_active_turn("disconnect")

    print(
        f"[felsic-voice] Full-Duplex WS Bridge listening on ws://{args.host}:{args.port}/backend "
        f"(fast={args.fast_url}, lang={args.language}, allowed_origin_ports={sorted(allowed_ports)})",
        flush=True,
    )
    async with websockets.serve(ws_handler, args.host, args.port, max_size=8 * 1024 * 1024):
        await asyncio.Future()


def main() -> None:
    home = Path.home()
    default_piper = str(home / ".local" / "share" / "felsic-voice-models" / "fr_FR-siwis-medium.onnx")
    ap = argparse.ArgumentParser(description="Felsic Local Full-Duplex Voice & Multi-Model Bridge")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fast-url", default="http://127.0.0.1:8081")
    ap.add_argument("--fast-model", default="Qwen3.5-4B-Q4_0.gguf")
    ap.add_argument("--heavy-url", default="")
    ap.add_argument("--heavy-model", default="")
    ap.add_argument("--language", default="fr")
    ap.add_argument("--stt-backend", choices=["whisper", "tinyasr", "auto"], default="whisper")
    ap.add_argument("--tinyasr-dir", default="")
    ap.add_argument("--tinyasr-lib", default="")
    ap.add_argument("--tinyasr-threads", type=int, default=4)
    ap.add_argument("--whisper-model", default="small")
    ap.add_argument("--whisper-device", default="cpu")
    ap.add_argument("--whisper-compute", default="int8")
    ap.add_argument("--piper-model", default=default_piper)
    ap.add_argument("--allowed-origin-ports", default="8090")
    ap.add_argument("--allow-no-origin", action="store_true")
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
