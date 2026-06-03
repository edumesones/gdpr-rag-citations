import os
from pathlib import Path
from typing import Optional, List, Dict
import openai
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)


class LLMClient:
    def __init__(self):
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv("LLM_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        self.preferred = os.getenv("PREFERRED_PROVIDER", "openrouter")
        self._client: Optional[openai.OpenAI] = None
        self._provider: Optional[str] = None

    def _mk_client(self, provider: str) -> openai.OpenAI:
        if provider == "openrouter":
            return openai.OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.openrouter_key,
            )
        elif provider == "gemini":
            return openai.OpenAI(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key=self.gemini_key,
            )
        raise ValueError(f"Unknown provider: {provider}")

    def _get_client(self) -> openai.OpenAI:
        if self._client is not None:
            return self._client
        for provider in [self.preferred, "openrouter", "gemini"]:
            if provider == "openrouter" and not self.openrouter_key:
                continue
            if provider == "gemini" and not self.gemini_key:
                continue
            try:
                client = self._mk_client(provider)
                # Quick sanity check with a cheap call not possible; just instantiate
                self._client = client
                self._provider = provider
                return client
            except Exception:
                continue
        raise RuntimeError("No LLM provider available. Check your .env keys.")

    def _current_model(self) -> str:
        if self._provider == "gemini":
            return self.gemini_model
        return self.model

    def ask(self, system: str, user: str, temperature: float = 0.2) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self._current_model(),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""
