import os
from openai import OpenAI
from .base import AIPlatform


class OpenAIProvider(AIPlatform):
    def __init__(self, api_key: str, system_prompt: str = None):
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.client = OpenAI(api_key=self.api_key)
        self.model = "gpt-4o"  # or "gpt-3.5-turbo", "gpt-4", etc.

    def chat(self, prompt: str) -> str:
        messages = []

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages
        )

        return response.choices[0].message.content
