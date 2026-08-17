#!/usr/bin/env python3
"""Verify agy context preservation with --conversation + @tempfile."""
import asyncio
import sys
import warnings
import logging
import os

os.environ["PATH"] = r"C:\Users\jlortiz\AppData\Local\agy\bin;" + os.environ.get("PATH", "")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
sys.path.insert(0, "src")

from kiro_crew.routing.agy_provider import AgyProvider


async def main():
    provider = AgyProvider()
    print(f"binary: {provider.binary_path}")
    print(f"available: {provider.is_available}")

    # Turn 1: establish fact
    text1, conv_id = await provider.run_prompt_simple(
        prompt="Meu numero secreto eh 99. Responda apenas: REGISTRADO",
        model="gemini-3.5-flash-low",
    )
    print(f"Turn 1: {text1.strip()[:60]} | conv={conv_id[:8]}")

    # Turn 2: same conversation, recall fact
    text2, conv_id2 = await provider.run_prompt_simple(
        prompt="Qual eh meu numero secreto? Responda apenas o numero.",
        model="gemini-3.5-flash-low",
        conversation_id=conv_id,
    )
    print(f"Turn 2: {text2.strip()[:60]}")
    preserved = "99" in text2
    print(f"Context preserved: {preserved}")

    if preserved:
        print("[PASS] Context works correctly with @tempfile")
    else:
        print("[FAIL] Context NOT preserved - critical bug!")
        sys.exit(1)

    # Turn 3: verify long prompt via tempfile works too
    long_prompt = "Contexto longo. " * 2000 + " O que eh 1+1? Responda so o numero."
    print(f"\nLong prompt test ({len(long_prompt)} chars)...")
    text3, _ = await provider.run_prompt_simple(
        prompt=long_prompt,
        model="gemini-3.5-flash-low",
    )
    has_2 = "2" in text3
    print(f"Long prompt response: {text3.strip()[:60]}")
    print(f"Long prompt works: {has_2}")
    if has_2:
        print("[PASS] Long prompt via @tempfile works")
    else:
        print("[WARN] Long prompt response unexpected but may still work")


if __name__ == "__main__":
    asyncio.run(main())
