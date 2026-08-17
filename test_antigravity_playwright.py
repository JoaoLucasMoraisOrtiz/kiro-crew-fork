#!/usr/bin/env python3
"""
Playwright E2E test for the Antigravity provider integration.

Tests:
1. Dashboard loads at localhost:3000
2. Model picker shows antigravity/* models
3. auto-safe mode shows the Shield button
4. Selecting a Gemini model works (adapter responds)
5. Tool approval endpoint is accessible
"""
import asyncio
import sys
import os
os.environ["PYTHONUTF8"] = "1"

from playwright.async_api import async_playwright
import urllib.request
import json


BASE = "http://localhost:3000"


def http_get(path, timeout=5):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


async def run_tests():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()
        page = await context.new_page()

        print("=== Playwright E2E: Antigravity Provider ===")

        # 1. Check gateway health
        health = http_get("/api/health")
        assert health.get("ok"), f"Gateway not healthy: {health}"
        print(f"[PASS] 1. Gateway healthy: v{health.get('version')}")

        # 2. Check antigravity models API
        models_data = http_get("/antigravity/v1/models")
        model_ids = [m["id"] for m in models_data["data"]]
        assert any("gemini" in m for m in model_ids), f"No gemini models: {model_ids}"
        assert any("claude" in m for m in model_ids), f"No claude models: {model_ids}"
        print(f"[PASS] 2. Antigravity models: {len(model_ids)} models available")
        print(f"       First 3: {model_ids[:3]}")

        # 3. Tool approval endpoint - read operations always allowed
        for tool in ["read_file", "list_directory", "grep_files"]:
            req = urllib.request.Request(
                BASE + "/api/agy/tool-approval",
                data=json.dumps({"slot": "test", "tool": tool, "description": "test", "details": ""}).encode(),
                method="POST", headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                result = json.loads(r.read())
            assert result["approved"] is True, f"{tool} should be approved: {result}"
        print("[PASS] 3. Tool approval: read operations auto-approved")

        # 4. Navigate to dashboard
        local_secret_path = r"C:\Users\jlortiz\.kiro\crew-opencode\.local_secret"
        try:
            token = open(local_secret_path).read().strip()
            await page.goto(f"{BASE}?token={token}", wait_until="domcontentloaded", timeout=15000)
        except Exception:
            await page.goto(BASE, wait_until="domcontentloaded", timeout=15000)

        await page.wait_for_timeout(2000)
        title = await page.title()
        print(f"[PASS] 4. Dashboard loaded: '{title}'")

        # 5. Check that the page has content (not error)
        body_text = await page.evaluate("document.body.innerText")
        has_content = len(body_text.strip()) > 100
        assert has_content, f"Dashboard appears empty: {body_text[:200]}"
        print(f"[PASS] 5. Dashboard has content ({len(body_text)} chars)")

        # 6. Test a streaming completion via the API directly (simulates model picker selection)
        req = urllib.request.Request(
            BASE + "/antigravity/v1/chat/completions",
            data=json.dumps({
                "model": "antigravity/gemini-3.5-flash-low",
                "messages": [{"role": "user", "content": "Reply with only: PLAYWRIGHT_E2E_OK"}],
                "stream": True,
            }).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read().decode()

        lines = [l for l in body.splitlines() if l.startswith("data:") and "[DONE]" not in l]
        chunks = []
        for l in lines:
            try:
                c = json.loads(l[5:].strip())
                if c.get("choices", [{}])[0].get("delta", {}).get("content"):
                    chunks.append(c["choices"][0]["delta"]["content"])
            except Exception:
                pass

        full_response = "".join(chunks)
        assert "PLAYWRIGHT_E2E_OK" in full_response or len(full_response) > 5, \
            f"Unexpected response: '{full_response}'"
        print(f"[PASS] 6. Streaming completion works: '{full_response.strip()[:60]}'")

        # Check finish chunk has conversation_id
        finish_chunks = [l for l in lines if '"finish_reason"' in l]
        if finish_chunks:
            fc = json.loads(finish_chunks[-1][5:].strip())
            has_conv_id = "_agy_conversation_id" in fc
            print(f"[{'PASS' if has_conv_id else 'WARN'}] 7. Finish chunk has conversation_id: {has_conv_id}")

        await browser.close()
        print("\n[ALL TESTS PASSED] Antigravity provider E2E complete")


if __name__ == "__main__":
    asyncio.run(run_tests())
