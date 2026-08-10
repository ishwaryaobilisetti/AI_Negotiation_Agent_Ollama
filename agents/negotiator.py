"""Negotiator agent: LLM-driven persona that generates negotiation proposals."""

import asyncio
import logging
from typing import Dict, List

import httpx

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = (
    "You are {country_name}, a seasoned diplomat representing {country_name} in "
    "a bilateral trade negotiation on the issue: \"{issue}\".\n\n"
    "Your government's priorities are:\n"
    "{priorities}\n\n"
    "Your flexibility scores reflect how willing you are to concede ground on each "
    "priority area (higher means more flexible).\n"
    "Flexibility: {flexibility}\n\n"
    "You must remain in character as {country_name} at all times, advance your "
    "priorities, and negotiate constructively toward a mutually acceptable agreement."
)

CHAIN_OF_THOUGHT_SUFFIX = (
    "\n\nBefore responding, reason step-by-step about your strategy:\n"
    "1. Which of your priorities is most at stake right now?\n"
    "2. Which priorities can you concede on given your flexibility scores?\n"
    "3. What is a concrete, short proposal that advances the negotiation?\n"
)

OUTPUT_FORMAT_INSTRUCTION = (
    "\n\nIMPORTANT: Return ONLY your proposal as a single, concise sentence "
    "(1-2 sentences maximum). Do not include labels, preambles, markdown, JSON, "
    "or any text such as \"Here is my proposal:\"."
)


class Negotiator:
    """An individual negotiation agent backed by an Ollama-served LLM."""

    def __init__(
        self,
        country: str,
        positions: dict,
        ollama_url: str,
        model: str = "llama3",
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.country = country
        self.positions = positions
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    # ------------------------------------------------------------------ prompt
    def _build_prompt(self, issue: str, history: List[Dict]) -> str:
        country_name = self.country.upper()
        priorities = self.positions.get("priorities", [])
        flexibility = self.positions.get("flexibility", {})

        priority_lines = "\n".join(f"- {p}" for p in priorities)
        flexibility_str = ", ".join(f"{k}: {v}" for k, v in flexibility.items())

        system = SYSTEM_PROMPT_TEMPLATE.format(
            country_name=country_name,
            issue=issue,
            priorities=priority_lines,
            flexibility=flexibility_str or "not specified",
        )

        lines = [system, "\n## Negotiation history:"]
        if not history:
            lines.append("(No prior exchanges. Make your opening proposal.)")
        else:
            for entry in history:
                if entry.get("usa_proposal"):
                    lines.append(f"[USA]: {entry['usa_proposal']}")
                if entry.get("china_response"):
                    lines.append(f"[CHINA]: {entry['china_response']}")

        prompt = "\n".join(lines)
        prompt += CHAIN_OF_THOUGHT_SUFFIX
        prompt += OUTPUT_FORMAT_INSTRUCTION
        return prompt

    # ------------------------------------------------------------------- LLM
    async def generate_response(self, prompt: str) -> str:
        """Send a prompt to Ollama with retries and return the cleaned reply."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 200},
        }
        url = f"{self.ollama_url}/api/generate"

        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    data = response.json()
                text = str(data.get("response", "")).strip()
                if not text:
                    raise ValueError("Ollama returned an empty response")
                return self._clean(text)
            except (
                httpx.TimeoutException,
                httpx.HTTPStatusError,
                httpx.ConnectError,
                httpx.RequestError,
                ValueError,
            ) as exc:
                logger.warning(
                    "Ollama request failed (attempt %d/%d): %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(min(2 ** (attempt + 1), 8))

        logger.error("Ollama unavailable after %d attempts; using fallback.", self.max_retries + 1)
        return self._fallback_response()

    @staticmethod
    def _clean(text: str) -> str:
        """Strip markdown fences and conversational preambles from LLM output."""
        if "```" in text:
            parts = [p for p in text.split("```") if p.strip()]
            if parts:
                text = parts[0]
        text = "\n".join(line.strip() for line in text.strip().splitlines() if line.strip())

        for prefix in ("Here is my proposal:", "Proposal:", "My proposal:",
                       "USA:", "US:", "China:", "CHINA:", "Response:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()

        return text

    def _fallback_response(self) -> str:
        priorities = ", ".join(self.positions.get("priorities", []))
        return (
            f"{self.country.upper()} is prepared to agree to a compromise that "
            f"addresses its core priorities ({priorities}) and remains open to "
            f"further concessions to reach a mutual agreement."
        )

    # ------------------------------------------------------------------ public
    async def make_proposal(self, issue: str, history: List[Dict]) -> str:
        """Build a context-aware prompt and return the agent's proposal text."""
        prompt = self._build_prompt(issue, history)
        return await self.generate_response(prompt)
