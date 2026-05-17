import gc
import inspect
import importlib.util
import os
import tempfile
import wave
from typing import Dict

import numpy as np
import torch
from pyannote.audio import Pipeline
from pyannote.audio.core import task as pyannote_task
import whisper

from comfy.utils import ProgressBar

LLM_MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "LLM"))
LLM_EMPTY_MSG = "Download any LLM to the models_LLM folder"
TRANSLATION_LANGUAGES = [
    "none",
    "English",
    "French",
    "Spanish",
    "German",
    "Italian",
    "Portuguese",
    "Dutch",
    "Russian",
    "Arabic",
    "Hindi",
    "Japanese",
    "Korean",
    "Chinese (Simplified)",
]
_TRANSLATION_CACHE = {"model_id": None, "backend": None, "tokenizer": None, "processor": None, "model": None}
_DRAMABOX_NODE_CACHE = {"cls": None, "instance": None}


def _log_progress(msg: str) -> None:
    print(f"[AudioTranslator] {msg}", flush=True)


def _get_llm_model_choices():
    if not os.path.isdir(LLM_MODELS_DIR):
        return [LLM_EMPTY_MSG]
    choices = []
    for root, _, files in os.walk(LLM_MODELS_DIR):
        if "config.json" in files:
            rel_dir = os.path.relpath(root, LLM_MODELS_DIR).replace("\\", "/")
            choices.append(rel_dir)
    return sorted(set(choices)) if choices else [LLM_EMPTY_MSG]


def _resolve_llm_model_id(selection: str) -> str:
    if not selection or selection == LLM_EMPTY_MSG:
        return ""
    full = os.path.join(LLM_MODELS_DIR, selection.replace("/", os.sep))
    return full if os.path.exists(full) else selection


def _load_translation_model(model_id: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, AutoProcessor

    if _TRANSLATION_CACHE["model_id"] == model_id and _TRANSLATION_CACHE["model"] is not None:
        return (
            _TRANSLATION_CACHE["backend"],
            _TRANSLATION_CACHE["tokenizer"],
            _TRANSLATION_CACHE["processor"],
            _TRANSLATION_CACHE["model"],
        )

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model_type = str(getattr(cfg, "model_type", "")).lower()
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    if "vl" in model_type:
        backend = "vl"
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        tokenizer = None
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map="auto", trust_remote_code=True)
    else:
        backend = "causal"
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        processor = None
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="auto", trust_remote_code=True)

    _TRANSLATION_CACHE["model_id"] = model_id
    _TRANSLATION_CACHE["backend"] = backend
    _TRANSLATION_CACHE["tokenizer"] = tokenizer
    _TRANSLATION_CACHE["processor"] = processor
    _TRANSLATION_CACHE["model"] = model
    return backend, tokenizer, processor, model


def _offload_translation_model() -> None:
    model = _TRANSLATION_CACHE.get("model")
    if model is not None:
        try:
            model.to("cpu")
        except Exception:
            pass
    _TRANSLATION_CACHE["model_id"] = None
    _TRANSLATION_CACHE["backend"] = None
    _TRANSLATION_CACHE["tokenizer"] = None
    _TRANSLATION_CACHE["processor"] = None
    _TRANSLATION_CACHE["model"] = None
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _offload_runtime_models() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _translate_utterance_text(text: str, target_language: str, backend: str, tokenizer, processor, model) -> str:
    prompt = (
        f"Translate the following utterance to {target_language}. "
        "Return only the translation, no metadata, no speaker label, no timestamp.\n\n"
        f"Utterance:\n{text}"
    )
    if backend == "vl":
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        model_input_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[model_input_text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=0.0)
        prompt_len = inputs["input_ids"].shape[1]
        translated = processor.batch_decode(output[:, prompt_len:], skip_special_tokens=True)[0].strip()
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        translated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return translated if translated else text


def _translate_dialogue_text(dialogue_text: str, target_language: str, llm_model: str) -> str:
    if not dialogue_text.strip() or target_language == "none":
        return dialogue_text

    model_id = _resolve_llm_model_id(llm_model)
    if not model_id:
        return dialogue_text

    backend, tokenizer, processor, model = _load_translation_model(model_id)
    try:
        out_lines = []
        for line in dialogue_text.splitlines():
            if ": " not in line:
                out_lines.append(line)
                continue
            prefix, utterance = line.split(": ", 1)
            translated = _translate_utterance_text(utterance.strip(), target_language, backend, tokenizer, processor, model)
            out_lines.append(f"{prefix}: {translated}")
        return "\n".join(out_lines)
    finally:
        _offload_translation_model()


def _translate_entries(entries, target_language: str, llm_model: str):
    if target_language == "none":
        return entries
    model_id = _resolve_llm_model_id(llm_model)
    if not model_id:
        return entries

    backend, tokenizer, processor, model = _load_translation_model(model_id)
    try:
        out = []
        for e in entries:
            translated = _translate_utterance_text(e["text"], target_language, backend, tokenizer, processor, model)
            item = dict(e)
            item["translated_text"] = translated
            out.append(item)
        return out
    finally:
        _offload_translation_model()


def _write_wav(path: str, mono_audio: np.ndarray, sample_rate: int) -> None:
    pcm16 = (mono_audio * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def _configure_torch_safe_globals() -> None:
    serialization = getattr(torch, "serialization", None)
    torch_version_mod = getattr(torch, "torch_version", None)
    torch_version_cls = getattr(torch_version_mod, "TorchVersion", None)
    add_safe_globals = getattr(serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        return
    safe = []
    if torch_version_cls is not None:
        safe.append(torch_version_cls)
    for name in dir(pyannote_task):
        value = getattr(pyannote_task, name, None)
        if isinstance(value, type) and getattr(value, "__module__", "") == pyannote_task.__name__:
            safe.append(value)
    if safe:
        add_safe_globals(safe)


def _load_pipeline_with_inspect_guard(token: str):
    original_stack = inspect.stack

    def _safe_stack(context=0):
        return []

    inspect.stack = _safe_stack
    try:
        hf_kwargs = {}
        if token:
            params = inspect.signature(Pipeline.from_pretrained).parameters
            if "use_auth_token" in params:
                hf_kwargs["use_auth_token"] = token
            elif "token" in params:
                hf_kwargs["token"] = token
            elif "auth_token" in params:
                hf_kwargs["auth_token"] = token
            else:
                os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
        return Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", **hf_kwargs)
    finally:
        inspect.stack = original_stack


def _format_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins = total // 60
    secs = total % 60
    return f"{mins}:{secs:02d}"


def _iter_diarization_tracks_compat(diarization_obj):
    candidate = diarization_obj
    if not hasattr(candidate, "itertracks"):
        candidate = getattr(diarization_obj, "speaker_diarization", candidate)
    if not hasattr(candidate, "itertracks") and isinstance(diarization_obj, dict):
        candidate = diarization_obj.get("speaker_diarization", diarization_obj)
    if not hasattr(candidate, "itertracks"):
        raise TypeError(f"Unsupported diarization output type: {type(diarization_obj).__name__}")
    for turn, _, speaker in candidate.itertracks(yield_label=True):
        yield turn, speaker


def _pick_speaker_for_segment(seg_start: float, seg_end: float, diar_turns):
    best_speaker, best_overlap = None, 0.0
    for start, end, speaker in diar_turns:
        overlap = max(0.0, min(seg_end, end) - max(seg_start, start))
        if overlap > best_overlap:
            best_overlap, best_speaker = overlap, speaker
    return best_speaker, best_overlap


def _normalize_waveform_tensor(audio: Dict[str, torch.Tensor]) -> torch.Tensor:
    waveform = audio.get("waveform")
    if waveform is None:
        raise ValueError("Audio input is missing 'waveform'.")
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)

    if waveform.ndim == 1:
        # (time,) -> (channel=1, time)
        waveform = waveform.unsqueeze(0)
    elif waveform.ndim == 2:
        # Could be (channel, time) or (batch, time). Keep the best default:
        # if first dim looks like channels, keep as-is; otherwise treat first dim as batch.
        if waveform.shape[0] > 8 and waveform.shape[1] <= 8:
            waveform = waveform.transpose(0, 1)
    elif waveform.ndim == 3:
        # Common Comfy shape: (batch, channel, time)
        waveform = waveform[0]
    else:
        raise ValueError(f"Unsupported waveform shape: {tuple(waveform.shape)}")

    if waveform.ndim != 2:
        raise ValueError(f"Could not normalize waveform to (channel, time). Got shape: {tuple(waveform.shape)}")
    if waveform.shape[0] == 0 or waveform.shape[1] == 0:
        raise ValueError("Audio waveform is empty.")
    return waveform.detach().cpu().to(torch.float32).contiguous()


def _run_diarization_text(audio: Dict[str, torch.Tensor], hf_token: str, whisper_model: str, merge_consecutive_speaker: bool) -> str:
    token = (hf_token or "").strip()
    sample_rate = int(audio.get("sample_rate", 16000))
    waveform_ct = _normalize_waveform_tensor(audio)
    diar_waveform = waveform_ct
    mono_audio = waveform_ct.mean(dim=0).numpy().astype(np.float32)
    if mono_audio.size == 0:
        return ""

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav_path = tmp.name

    try:
        _write_wav(tmp_wav_path, mono_audio, sample_rate)

        _configure_torch_safe_globals()
        pipeline = _load_pipeline_with_inspect_guard(token)
        diar_input = {"waveform": diar_waveform, "sample_rate": sample_rate}
        diarization = pipeline(diar_input)

        diar_turns = []
        speaker_order = []
        for turn, speaker in _iter_diarization_tracks_compat(diarization):
            speaker = str(speaker)
            diar_turns.append((float(turn.start), float(turn.end), speaker))
            if speaker not in speaker_order:
                speaker_order.append(speaker)

        speaker_to_letter = {speaker: chr(ord("A") + idx) for idx, speaker in enumerate(speaker_order)}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        asr_model = whisper.load_model(whisper_model, device=device)
        asr = asr_model.transcribe(
            tmp_wav_path,
            verbose=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.7,
            logprob_threshold=-1.0,
        )

        entries = []
        for segment in (asr.get("segments") or []):
            seg_start = float(segment.get("start", 0.0))
            seg_end = float(segment.get("end", seg_start))
            text = (segment.get("text") or "").strip()
            if not text:
                continue

            speaker, overlap = _pick_speaker_for_segment(seg_start, seg_end, diar_turns)
            if speaker is None or overlap <= 0.0:
                continue

            letter = speaker_to_letter.get(speaker, "A")
            entries.append((seg_start, f"Speaker {letter}", text))

        if merge_consecutive_speaker and entries:
            merged = []
            cur_start, cur_speaker, cur_text = entries[0]
            for seg_start, speaker_label, text in entries[1:]:
                if speaker_label == cur_speaker:
                    cur_text = f"{cur_text} {text}".strip()
                else:
                    merged.append((cur_start, cur_speaker, cur_text))
                    cur_start, cur_speaker, cur_text = seg_start, speaker_label, text
            merged.append((cur_start, cur_speaker, cur_text))
            entries = merged

        return "\n".join([f"{_format_mmss(ts)} {spk}: {txt}" for ts, spk, txt in entries])
    finally:
        try:
            os.remove(tmp_wav_path)
        except OSError:
            pass


def _run_diarization_entries(audio: Dict[str, torch.Tensor], hf_token: str, whisper_model: str, merge_consecutive_speaker: bool):
    token = (hf_token or "").strip()
    sample_rate = int(audio.get("sample_rate", 16000))
    waveform_ct = _normalize_waveform_tensor(audio)
    diar_waveform = waveform_ct
    mono_audio = waveform_ct.mean(dim=0).numpy().astype(np.float32)
    if mono_audio.size == 0:
        return [], []

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav_path = tmp.name

    try:
        _write_wav(tmp_wav_path, mono_audio, sample_rate)
        _configure_torch_safe_globals()
        pipeline = _load_pipeline_with_inspect_guard(token)
        diar_input = {"waveform": diar_waveform, "sample_rate": sample_rate}
        diarization = pipeline(diar_input)

        diar_turns = []
        speaker_order = []
        for turn, speaker in _iter_diarization_tracks_compat(diarization):
            speaker = str(speaker)
            diar_turns.append((float(turn.start), float(turn.end), speaker))
            if speaker not in speaker_order:
                speaker_order.append(speaker)

        speaker_to_letter = {speaker: chr(ord("A") + idx) for idx, speaker in enumerate(speaker_order)}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        asr_model = whisper.load_model(whisper_model, device=device)
        asr = asr_model.transcribe(
            tmp_wav_path,
            verbose=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.7,
            logprob_threshold=-1.0,
        )

        entries = []
        for segment in (asr.get("segments") or []):
            seg_start = float(segment.get("start", 0.0))
            seg_end = float(segment.get("end", seg_start))
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            speaker, overlap = _pick_speaker_for_segment(seg_start, seg_end, diar_turns)
            if speaker is None or overlap <= 0.0:
                continue
            entries.append(
                {
                    "start": seg_start,
                    "end": seg_end,
                    "speaker": speaker,
                    "speaker_label": f"Speaker {speaker_to_letter.get(speaker, 'A')}",
                    "text": text,
                }
            )

        if merge_consecutive_speaker and entries:
            merged = []
            cur = dict(entries[0])
            for e in entries[1:]:
                if e["speaker"] == cur["speaker"] and e["start"] <= cur["end"] + 0.6:
                    cur["end"] = max(cur["end"], e["end"])
                    cur["text"] = f"{cur['text']} {e['text']}".strip()
                else:
                    merged.append(cur)
                    cur = dict(e)
            merged.append(cur)
            entries = merged

        return entries, diar_turns
    finally:
        # Hard offload before DramaBox stage to reduce VRAM pressure and reload overhead.
        try:
            del asr_model
        except Exception:
            pass
        try:
            del pipeline
        except Exception:
            pass
        _offload_runtime_models()
        try:
            os.remove(tmp_wav_path)
        except OSError:
            pass


def _build_dialogue_text(entries) -> str:
    return "\n".join([f"{_format_mmss(e['start'])} {e['speaker_label']}: {e['translated_text']}" for e in entries])


def _clip_audio_channel_time(waveform_ct: torch.Tensor, sample_rate: int, start_s: float, end_s: float) -> torch.Tensor:
    total = waveform_ct.shape[1]
    s0 = max(0, int(round(start_s * sample_rate)))
    s1 = min(total, int(round(end_s * sample_rate)))
    if s1 <= s0:
        return waveform_ct[:, :1]
    return waveform_ct[:, s0:s1]


def _build_voice_samples_per_speaker(waveform_ct: torch.Tensor, sample_rate: int, diar_turns, min_ref_s: float = 3.0, max_ref_s: float = 12.0):
    per_speaker = {}
    for start, end, speaker in diar_turns:
        per_speaker.setdefault(speaker, []).append((start, end))

    out = {}
    for speaker, spans in per_speaker.items():
        spans = sorted(spans, key=lambda x: x[0])
        chunks = []
        acc = 0.0
        for st, en in spans:
            dur = max(0.0, en - st)
            if dur <= 0.0:
                continue
            clip = _clip_audio_channel_time(waveform_ct, sample_rate, st, en)
            if clip.shape[1] <= 1:
                continue
            chunks.append(clip)
            acc += dur
            if acc >= max_ref_s:
                break
        if not chunks:
            continue
        ref = torch.cat(chunks, dim=1)
        target_min = int(min_ref_s * sample_rate)
        if ref.shape[1] < target_min and ref.shape[1] > 0:
            reps = (target_min // ref.shape[1]) + 1
            ref = ref.repeat(1, reps)[:, :target_min]
        target_max = int(max_ref_s * sample_rate)
        if ref.shape[1] > target_max:
            ref = ref[:, :target_max]
        out[speaker] = {"waveform": ref.unsqueeze(0).contiguous(), "sample_rate": sample_rate}
    return out


def _load_dramabox_node():
    if _DRAMABOX_NODE_CACHE["instance"] is not None:
        return _DRAMABOX_NODE_CACHE["instance"]

    this_dir = os.path.dirname(__file__)
    drama_nodes_path = os.path.abspath(os.path.join(this_dir, "..", "ComfyUI-DramaBox", "nodes.py"))
    if not os.path.exists(drama_nodes_path):
        raise FileNotFoundError(f"DramaBox node file not found: {drama_nodes_path}")

    spec = importlib.util.spec_from_file_location("comfyui_dramabox_nodes", drama_nodes_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    cls = getattr(module, "DramaBoxTTS", None)
    if cls is None:
        raise RuntimeError("DramaBoxTTS class not found in ComfyUI-DramaBox/nodes.py")
    inst = cls()
    _DRAMABOX_NODE_CACHE["cls"] = cls
    _DRAMABOX_NODE_CACHE["instance"] = inst
    return inst


def _to_mono_1d(audio_obj: Dict[str, torch.Tensor]) -> torch.Tensor:
    wf = audio_obj["waveform"]
    if wf.ndim == 3:
        wf = wf[0]
    if wf.ndim == 2:
        wf = wf.mean(dim=0)
    elif wf.ndim != 1:
        wf = wf.reshape(-1)
    return wf.detach().cpu().to(torch.float32).contiguous()


def _resample_if_needed(wave: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    if src_sr == dst_sr:
        return wave
    if wave.numel() == 0:
        return wave
    import torchaudio.functional as AF
    return AF.resample(wave.unsqueeze(0), src_sr, dst_sr).squeeze(0)


def _synthesize_dramabox_timeline(entries, translation_language: str, waveform_ct: torch.Tensor, sample_rate: int, diar_turns):
    if not entries:
        return {"waveform": torch.zeros(1, 1, 1, dtype=torch.float32), "sample_rate": sample_rate}

    dramabox = _load_dramabox_node()
    speaker_refs = _build_voice_samples_per_speaker(waveform_ct, sample_rate, diar_turns)
    if not speaker_refs:
        fallback = {"waveform": waveform_ct.unsqueeze(0), "sample_rate": sample_rate}
        speaker_refs = {"_fallback": fallback}

    output_sr = None
    chunks = []
    prev_end = 0.0
    seed_base = 1337
    lang_tag = translation_language if translation_language and translation_language != "none" else "target language"

    for idx, e in enumerate(sorted(entries, key=lambda x: x["start"])):
        gap = max(0.0, float(e["start"]) - float(prev_end))
        speaker_key = e["speaker"] if e["speaker"] in speaker_refs else next(iter(speaker_refs.keys()))
        voice_sample = speaker_refs[speaker_key]
        line_text = e.get("translated_text") or e.get("text") or ""
        prompt = f'The person says with a {lang_tag} accent: "{line_text}"'

        generated = dramabox.generate(
            text=prompt,
            quantization="4bit",
            cfg_scale=2.5,
            stg_scale=1.5,
            voice_sample=voice_sample,
            seed=seed_base + idx,
            duration_multiplier=1.0,
            keep_models_warm=True,
            strict_ref_audio_length=False,
        )[0]

        gen_sr = int(generated["sample_rate"])
        mono = _to_mono_1d(generated)
        if output_sr is None:
            output_sr = gen_sr
        mono = _resample_if_needed(mono, gen_sr, output_sr)

        if gap > 0.0:
            silence_samples = max(1, int(round(gap * output_sr)))
            chunks.append(torch.zeros(silence_samples, dtype=torch.float32))
        chunks.append(mono)
        prev_end = max(float(prev_end), float(e["end"]))

    if output_sr is None:
        output_sr = sample_rate
    if not chunks:
        out = torch.zeros(1, dtype=torch.float32)
    else:
        out = torch.cat(chunks, dim=0).clamp(-1.0, 1.0)
    return {"waveform": out.unsqueeze(0).unsqueeze(0), "sample_rate": output_sr}


class AudioTranslatorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "hf_token": ("STRING", {"multiline": False, "default": ""}),
                "whisper_model": (["tiny", "base", "small", "medium", "large", "turbo"], {"default": "small"}),
                "merge_consecutive_speaker": ("BOOLEAN", {"default": True}),
                "translation_language": (TRANSLATION_LANGUAGES, {"default": "none"}),
                "llm_model": (_get_llm_model_choices(),),
            },
        }

    RETURN_TYPES = ("STRING", "AUDIO")
    RETURN_NAMES = ("dialogue_text", "dubbed_audio")
    FUNCTION = "translate_audio"
    CATEGORY = "audio"

    def translate_audio(self, audio, hf_token, whisper_model, merge_consecutive_speaker, translation_language, llm_model):
        pbar = ProgressBar(4)
        pbar.update_absolute(0, 4)

        decoded_audio = audio
        waveform_ct = _normalize_waveform_tensor(decoded_audio)
        sample_rate = int(decoded_audio.get("sample_rate", 16000))
        pbar.update_absolute(1, 4)

        entries, diar_turns = _run_diarization_entries(decoded_audio, hf_token, whisper_model, bool(merge_consecutive_speaker))
        pbar.update_absolute(2, 4)

        if translation_language != "none":
            entries = _translate_entries(entries, translation_language, llm_model)
        else:
            for e in entries:
                e["translated_text"] = e["text"]
        dialogue_text = _build_dialogue_text(entries)

        # Ensure pyannote/whisper/qwen are fully offloaded before DramaBox.
        _offload_translation_model()
        _offload_runtime_models()
        dubbed_audio = _synthesize_dramabox_timeline(entries, translation_language, waveform_ct, sample_rate, diar_turns)
        pbar.update_absolute(3, 4)

        pbar.update_absolute(4, 4)
        return (dialogue_text, dubbed_audio)


NODE_CLASS_MAPPINGS = {
    "AudioTranslatorNode": AudioTranslatorNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AudioTranslatorNode": "Audio Translator (Pyannote+Whisper+Qwen)",
}
