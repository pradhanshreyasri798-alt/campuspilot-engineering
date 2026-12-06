from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"]) if os.getenv("GEMINI_API_KEY") else None


def _demo_digest() -> dict[str, Any]:
    return {
        "summary": "Three assignments need attention this week.",
        "priorities": ["Structural beam report", "Algorithms lab", "Data structures quiz"],
        "deadlines": ["Beam report: 2 days", "Algorithms lab: 4 days"],
        "announcements": ["Friday lab session moved to 2 PM"],
        "action_items": ["Review one structural concept", "Complete Dijkstra implementation", "Prepare quiz formula notes"],
        "mode": "offline-demo",
    }


def _demo_exam(subject: str, days: int) -> dict[str, Any]:
    return {
        "subject": subject,
        "overview": f"A {days}-day engineering-focused revision outline. Add your syllabus and configure GEMINI_API_KEY for a tailored plan.",
        "daily_plan": [
            {"day": day, "focus": "Core concepts and problem solving", "tasks": ["Review lecture notes", "Solve representative numericals", "Use active recall"]}
            for day in range(1, days + 1)
        ],
        "formula_sheet": ["Write formulas from memory", "Record assumptions and units", "Verify dimensional consistency"],
        "revision_strategy": ["Active recall", "Timed numerical practice", "Repeat weak topics"],
        "mock_test_plan": ["Attempt under exam conditions", "Analyze errors", "Revise weak areas"],
        "mode": "offline-demo",
    }


def _demo_lab(title: str, objective: str, observations: str) -> dict[str, Any]:
    return {
        "title": title,
        "aim": objective,
        "apparatus": ["Required instruments", "Samples or specimens", "Safety equipment"],
        "theory": "Describe the governing engineering principles, assumptions, and equations relevant to this experiment.",
        "procedure": ["Prepare the setup", "Calibrate instruments", "Record readings with units", "Repeat trials and compare"],
        "observations": observations,
        "calculations": "Show equations, substitutions, units, and uncertainty estimates using measured values.",
        "result": "Report the measured result and compare it with the theoretical or reference value.",
        "conclusion": "Summarize findings, limitations, and practical implications based on the actual observations.",
        "precautions": ["Calibrate instruments", "Avoid parallax error", "Follow laboratory safety instructions"],
        "mode": "offline-demo",
    }


async def _generate(prompt: str, fallback: dict[str, Any]) -> dict[str, Any]:
    """Use Gemini when configured; otherwise return a predictable offline demo result."""
    if _client is None:
        return fallback
    try:
        response = await _client.aio.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.25,
                response_mime_type="application/json",
            ),
        )
        result = json.loads(response.text or "")
        if not isinstance(result, dict):
            raise ValueError("Gemini response must be a JSON object")
        result["mode"] = "gemini"
        return result
    except Exception:
        # AI outages or malformed model output should not break core product workflows.
        fallback["mode"] = "offline-demo"
        return fallback


async def generate_digest(context: str) -> dict[str, Any]:
    prompt = (
        "You are an academic productivity assistant for engineering students. "
        "Return only a JSON object with string summary and arrays of strings: "
        "priorities, deadlines, announcements, action_items. Do not invent dates; "
        "distinguish inferred suggestions from facts.\nContext:\n" + context
    )
    return await _generate(prompt, _demo_digest())


async def generate_exam_plan(subject: str, syllabus: str, days: int) -> dict[str, Any]:
    prompt = (
        "Create a realistic engineering exam plan from the supplied syllabus. "
        "Return only JSON with keys subject, overview, daily_plan (array of objects "
        "with day, focus, tasks), formula_sheet (array of strings), revision_strategy "
        "(array of strings), mock_test_plan (array of strings). Do not claim syllabus "
        "topics absent from the source.\n"
        f"Subject: {subject}\nDays available: {days}\nSyllabus:\n{syllabus}"
    )
    return await _generate(prompt, _demo_exam(subject, days))


async def generate_lab_report(title: str, objective: str, observations: str) -> dict[str, Any]:
    prompt = (
        "Draft an engineering lab report using only provided experimental facts. "
        "Never fabricate readings or results; use placeholders when measurements are "
        "missing. Return only JSON with keys title, aim, apparatus (array), theory, "
        "procedure (array), observations, calculations, result, conclusion, precautions (array).\n"
        f"Title: {title}\nObjective: {objective}\nObservations:\n{observations}"
    )
    return await _generate(prompt, _demo_lab(title, objective, observations))
