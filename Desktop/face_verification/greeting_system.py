"""
Greeting System — Echo LLM Brain + TTS
========================================
- Uses Echo LLM to generate intelligent, contextual Azerbaijani greetings.
- Loads person metadata for personalised interactions.
- Falls back to template greetings if Echo is unavailable.
- TTS support (Chatterbox / pyttsx3) ready for when TTS API is provided.
"""

import json
import os
import re
import subprocess
import threading
import time
import tempfile
from datetime import datetime
from pathlib import Path

import requests


class GreetingSystem:
    def __init__(self, use_tts=False, use_llm=False, openai_api_key="",
                 cooldown=300, tts_engine="api", tts_language="az",
                 tts_device="cpu", tts_audio_prompt="", hf_token="",
                 echo_client=None,
                 tts_api_url="", tts_voice="Qiz2", tts_temperature=0.3):
        self.use_tts = use_tts
        self.use_llm = use_llm
        self.cooldown = cooldown
        self.tts_engine = tts_engine
        self.tts_language = tts_language
        self.tts_device = tts_device
        self.tts_audio_prompt = tts_audio_prompt
        self.hf_token = hf_token
        self.echo = echo_client

        # TTS API settings
        self.tts_api_url = tts_api_url
        self.tts_voice = tts_voice
        self.tts_temperature = tts_temperature

        self.pyttsx3_engine = None
        self.chatterbox_model = None
        self.chatterbox_sr = None
        self.openai_client = None
        self._history: dict[str, float] = {}
        self._tts_lock = threading.Lock()
        self._speaking = False
        self._metadata = self._load_metadata()

        # ── TTS init ─────────────────────────────────────
        if use_tts and tts_engine == "api":
            print(f"[TTS] Streaming API: {tts_api_url} voice={tts_voice}")
        elif use_tts and tts_engine == "chatterbox":
            self._cb_ready = threading.Event()
            threading.Thread(target=self._init_chatterbox, daemon=True).start()
        elif use_tts:
            try:
                import pyttsx3
                self.pyttsx3_engine = pyttsx3.init()
                self.pyttsx3_engine.setProperty("rate", 150)
            except Exception:
                print("[GREETING] pyttsx3 not available — TTS disabled")
                self.use_tts = False

        # ── Legacy OpenAI LLM init ───────────────────────────
        if use_llm and openai_api_key:
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=openai_api_key)
            except Exception:
                print("[GREETING] openai package not available — LLM disabled")
                self.use_llm = False

    # ── Chatterbox loader (runs in background) ────────────
    def _init_chatterbox(self):
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            from tokenizers import Tokenizer
            from chatterbox.tts import ChatterboxTTS
            from chatterbox.models.t3 import T3
            from chatterbox.models.t3.modules.t3_config import T3Config
            from chatterbox.models.tokenizers import EnTokenizer

            device = self.tts_device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
                print("[GREETING] CUDA not available, using CPU for TTS")

            print(f"[GREETING] Loading Chatterbox TTS on {device}...")

            BASE_REPO = "ResembleAI/chatterbox"
            AZ_REPO = "MergenAI/chatterbox-az-t3"
            token = self.hf_token or None

            tts = ChatterboxTTS.from_pretrained(device=device, repo_id=BASE_REPO, token=token)

            t3_path = hf_hub_download(repo_id=AZ_REPO, filename="t3_finetuned.safetensors", token=token)
            tok_path = hf_hub_download(repo_id=AZ_REPO, filename="tokenizer.json", token=token)

            az_state = load_file(t3_path)
            tokenizer = Tokenizer.from_file(tok_path)

            vocab_size = az_state["text_emb.weight"].shape[0]
            sot_id = tokenizer.token_to_id("[START]")
            eot_id = tokenizer.token_to_id("[STOP]")

            hp = T3Config()
            hp.text_tokens_dict_size = vocab_size
            hp.start_text_token = sot_id
            hp.stop_text_token = eot_id

            az_t3 = T3(hp=hp)
            az_t3.load_state_dict(az_state, strict=False)
            az_t3.to(device).eval()

            tts.t3 = az_t3
            tts.tokenizer = EnTokenizer(tok_path)

            self.chatterbox_model = tts
            self.chatterbox_sr = tts.sr
            self._cb_ready.set()
            print("[GREETING] Chatterbox AZ TTS ready!")

        except Exception as exc:
            print(f"[GREETING] Chatterbox init failed: {exc}")
            try:
                import pyttsx3
                self.pyttsx3_engine = pyttsx3.init()
                self.pyttsx3_engine.setProperty("rate", 150)
            except Exception:
                self.use_tts = False
            self._cb_ready.set()

    # ── Azerbaijani greeting generators (fallback) ────────
    @staticmethod
    def _time_greeting_az():
        hour = datetime.now().hour
        if hour < 12:
            return "Sabahınız xeyir"
        if hour < 17:
            return "Günortanız xeyir"
        return "Axşamınız xeyir"

    def _default_greeting(self, name):
        return f"{self._time_greeting_az()}, {name}! Xoş gəldiniz."

    # ── metadata helpers ──────────────────────────────────
    @staticmethod
    def _load_metadata() -> dict:
        meta_path = Path(__file__).parent / "person_metadata.json"
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def get_person_context(self, name: str) -> str:
        """Build an LLM-friendly context string for a person."""
        meta = self._metadata.get(name, {})
        if not meta:
            return f"Ad: {name}"
        parts = [f"Ad: {meta.get('full_name', name)}"]
        if meta.get("role"):
            parts.append(f"Vəzifə: {meta['role']}")
        if meta.get("department"):
            parts.append(f"Şöbə: {meta['department']}")
        if meta.get("bio"):
            parts.append(f"Haqqında: {meta['bio']}")
        if meta.get("interests"):
            parts.append(f"Maraqları: {', '.join(meta['interests'])}")
        if meta.get("notes"):
            parts.append(f"Qeydlər: {meta['notes']}")
        return "\n".join(parts)

    def reload_metadata(self):
        """Hot-reload metadata from disk."""
        self._metadata = self._load_metadata()

    # ── Echo LLM greeting ─────────────────────────────────
    def _echo_greeting(self, name):
        if not self.echo:
            return None
        try:
            person_context = self.get_person_context(name)
            response = self.echo.greet_person(
                person_id=name,
                person_context=person_context,
                event_type="arrival",
            )
            if response:
                return response.strip()
        except Exception as exc:
            print(f"[ECHO] Greeting error: {exc}")
        return None

    # ── TTS workers ──────────────────────────────────────
    def _speak_api(self, text):
        """Stream audio from TTS API through ffplay."""
        try:
            self._speaking = True
            payload = {
                "input": text,
                "voice": self.tts_voice,
                "stream_format": "audio",
                "temperature": self.tts_temperature,
            }
            player = subprocess.Popen(
                ["ffplay", "-autoexit", "-nodisp", "-loglevel", "quiet", "-"],
                stdin=subprocess.PIPE,
            )
            headers = {"Content-Type": "application/json; charset=utf-8"}
            with requests.post(self.tts_api_url, json=payload, headers=headers, stream=True, timeout=(5, 60)) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=4096):
                    if chunk:
                        player.stdin.write(chunk)
            player.stdin.close()
            player.wait()
        except Exception as exc:
            print(f"[TTS] API streaming error: {exc}")
        finally:
            self._speaking = False

    def _speak_chatterbox(self, text):
        try:
            import soundfile as sf
            import winsound

            if not self._cb_ready.wait(timeout=30):
                return
            if self.chatterbox_model is None:
                return

            with self._tts_lock:
                kwargs = dict(
                    text=text,
                    repetition_penalty=1.2,
                    temperature=0.8,
                    exaggeration=0.5,
                    cfg_weight=0.5,
                )
                if self.tts_audio_prompt and Path(self.tts_audio_prompt).exists():
                    kwargs["audio_prompt_path"] = self.tts_audio_prompt

                wav = self.chatterbox_model.generate(**kwargs)

                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                tmp_path = tmp.name
                tmp.close()
                sf.write(tmp_path, wav.squeeze(0).cpu().numpy(), self.chatterbox_sr)
                winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
                os.unlink(tmp_path)

        except Exception as exc:
            print(f"[GREETING] Chatterbox TTS error: {exc}")

    def _speak_pyttsx3(self, text):
        try:
            self.pyttsx3_engine.say(text)
            self.pyttsx3_engine.runAndWait()
        except Exception:
            pass

    # ── public API ────────────────────────────────────────
    def speak(self, text):
        """Speak arbitrary text using the configured TTS engine (non-blocking)."""
        if not self.use_tts:
            return
        speak_text = re.sub(r'\[TASK:.*?\]', '', text or "").strip()
        if not speak_text:
            return
        if self.tts_engine == "api" and self.tts_api_url:
            threading.Thread(target=self._speak_api, args=(speak_text,), daemon=True).start()
        elif hasattr(self, '_cb_ready') and (self.chatterbox_model is not None or not self._cb_ready.is_set()):
            threading.Thread(target=self._speak_chatterbox, args=(speak_text,), daemon=True).start()
        elif self.pyttsx3_engine:
            threading.Thread(target=self._speak_pyttsx3, args=(speak_text,), daemon=True).start()

    def greet(self, name):
        """
        Greet *name* if cooldown has elapsed.
        Uses Echo LLM → fallback template → optional TTS.
        Returns the greeting string, or None if suppressed.
        """
        now = time.time()
        if name in self._history and (now - self._history[name]) < self.cooldown:
            return None

        self._history[name] = now

        # 1. Try Echo LLM (the brain)
        greeting = self._echo_greeting(name)

        # 2. Fallback to template
        if not greeting:
            greeting = self._default_greeting(name)

        print(f"[ECHO] {greeting}")

        # 3. TTS — speak it out loud
        if self.use_tts:
            # Strip any [TASK:...] tags before speaking
            speak_text = re.sub(r'\[TASK:.*?\]', '', greeting).strip()
            if speak_text:
                if self.tts_engine == "api" and self.tts_api_url:
                    threading.Thread(target=self._speak_api, args=(speak_text,), daemon=True).start()
                elif hasattr(self, '_cb_ready') and (self.chatterbox_model is not None or not self._cb_ready.is_set()):
                    threading.Thread(target=self._speak_chatterbox, args=(speak_text,), daemon=True).start()
                elif self.pyttsx3_engine:
                    threading.Thread(target=self._speak_pyttsx3, args=(speak_text,), daemon=True).start()

        return greeting
