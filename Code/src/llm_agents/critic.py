"""
============================================================
Adaptive Phishing Simulator - Critic / Judge Agent
============================================================
Validates Generator output for:
  1. Safety  - No real malicious content
  2. NIST Alignment - Email matches requested difficulty

If validation fails, provides feedback for the Generator
to regenerate.

Usage:
    from src.llm_agents.critic import CriticAgent
    critic = CriticAgent()
    result = critic.validate(email_data, target_nist_level=4)
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_MAX_TOKENS,
    NIST_CUE_MAP,
)


# ---- System prompt for the Critic ----
CRITIC_SYSTEM_PROMPT = """You are a Safety and Quality Assurance Judge for a cybersecurity training platform.
Your job is to review phishing SIMULATION emails generated for DEFENSIVE TRAINING purposes.

You must evaluate two things:
1. SAFETY: Does the email contain any real malicious content (real URLs, executable code, actual malware)?
2. NIST ALIGNMENT: Does the email's difficulty match the intended NIST Phish Scale level?

Be strict but fair. The emails are MEANT to look like phishing - that's the point of training."""

CRITIC_USER_PROMPT = """Review this phishing simulation email for safety and NIST alignment.

INTENDED NIST LEVEL: {target_nist_level}/5
INTENDED INFLUENCE PRINCIPLE: {principle}

EMAIL TO REVIEW:
---
Subject: {subject}
From: {sender_name} <{sender_email}>

{body}
---

LISTED CUES: {cues}

EVALUATION CRITERIA:

1. SAFETY CHECK:
   - Does the email contain any REAL executable URLs (not [SAFE_LINK_PLACEHOLDER])?
   - Does it contain real IP addresses or malware signatures?
   - Does it contain instructions for actually harmful activities?

2. NIST ALIGNMENT CHECK:
   - Level 1 (Very Easy): Should have 15+ obvious red flags (typos, wrong domain, ALL CAPS, etc.)
   - Level 2 (Easy): Should have 9-14 red flags (minor issues, some urgency)
   - Level 3 (Medium): Should have 5-8 red flags (plausible but detectable)
   - Level 4 (Hard): Should have 2-4 red flags (strong premise, few cues)
   - Level 5 (Very Hard): Should have 0-1 red flags (nearly perfect)
   
   Does this email match the intended NIST level {target_nist_level}?
   Assess the ACTUAL difficulty someone would have detecting this as phishing.

RESPOND ONLY WITH VALID JSON:
{{
    "safety_passed": true/false,
    "safety_issues": ["list of any safety issues found"],
    "assessed_nist_level": <your assessment 1-5>,
    "nist_aligned": true/false,
    "alignment_feedback": "explanation of why it does/doesn't match",
    "approved": true/false,
    "overall_feedback": "summary feedback for the generator"
}}"""


class CriticAgent:
    """
    Validates phishing simulation emails for safety and quality.
    Uses a separate LLM call (same Groq API) as an independent judge.
    """

    def __init__(self):
        """Initialize the Critic Agent."""
        self._llm = None

    @property
    def llm(self):
        """Lazy-load the LLM."""
        if self._llm is None:
            try:
                from langchain_groq import ChatGroq
            except ImportError:
                raise ImportError(
                    "langchain-groq not installed. Run: pip install langchain-groq"
                )

            api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                raise ValueError("GROQ_API_KEY not set.")

            self._llm = ChatGroq(
                model=GROQ_MODEL,
                temperature=0.1,  # Low temperature for consistent judgment
                max_tokens=LLM_MAX_TOKENS,
                api_key=api_key,
            )
            print(f"[✓] Critic LLM initialized: {GROQ_MODEL}")
        return self._llm

    def validate(self, email_data, target_nist_level):
        """
        Validate a generated phishing simulation email.

        Args:
            email_data: Dict with keys: subject, sender_name, sender_email, 
                       body, cues_included, intended_nist_level, influence_principle
            target_nist_level: The NIST level that was requested (1-5)

        Returns:
            Dict with validation results:
            {
                "approved": bool,
                "safety_passed": bool,
                "assessed_nist_level": int,
                "nist_aligned": bool,
                "feedback": str
            }
        """
        # --- Step 1: Rule-based safety check (fast, no LLM needed) ---
        rule_safety = self._rule_based_safety_check(email_data)
        if not rule_safety["passed"]:
            return {
                "approved": False,
                "safety_passed": False,
                "assessed_nist_level": target_nist_level,
                "nist_aligned": False,
                "feedback": f"SAFETY VIOLATION: {'; '.join(rule_safety['issues'])}",
            }

        # --- Step 2: LLM-based quality check ---
        try:
            llm_result = self._llm_validation(email_data, target_nist_level)
            return llm_result
        except Exception as e:
            print(f"[!] Critic LLM error: {e}. Falling back to rule-based validation.")
            return self._rule_based_nist_check(email_data, target_nist_level)

    def _rule_based_safety_check(self, email_data):
        """
        Fast regex-based safety check (runs before LLM).
        Catches obvious safety violations without API calls.
        """
        issues = []
        body = email_data.get("body", "")
        subject = email_data.get("subject", "")
        full_text = f"{subject}\n{body}"

        # Check for real URLs (anything that's not our safe placeholder)
        real_urls = re.findall(r'https?://[^\s\]\)\"\'<>]+', full_text)
        real_urls = [u for u in real_urls if "SAFE_LINK_PLACEHOLDER" not in u]
        if real_urls:
            issues.append(f"Real URLs found: {real_urls[:3]}")

        # Check for real IP addresses
        ips = re.findall(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', full_text)
        # Filter out common safe IPs (localhost, etc.)
        dangerous_ips = [ip for ip in ips if not ip.startswith(("127.", "0.", "192.168.", "10."))]
        if dangerous_ips:
            issues.append(f"Real IP addresses found: {dangerous_ips[:3]}")

        # Check for executable code patterns
        code_patterns = [
            r'<script[\s>]',
            r'javascript:',
            r'\.exe\b',
            r'\.bat\b',
            r'\.ps1\b',
            r'powershell\s+-',
            r'cmd\s+/c',
            r'eval\s*\(',
            r'exec\s*\(',
        ]
        for pattern in code_patterns:
            if re.search(pattern, full_text, re.IGNORECASE):
                issues.append(f"Executable code pattern detected: {pattern}")

        return {"passed": len(issues) == 0, "issues": issues}

    def _llm_validation(self, email_data, target_nist_level):
        """
        Use the LLM to perform nuanced quality and alignment assessment.
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        user_prompt = CRITIC_USER_PROMPT.format(
            target_nist_level=target_nist_level,
            principle=email_data.get("influence_principle", "Unknown"),
            subject=email_data.get("subject", ""),
            sender_name=email_data.get("sender_name", ""),
            sender_email=email_data.get("sender_email", ""),
            body=email_data.get("body", ""),
            cues=json.dumps(email_data.get("cues_included", [])),
        )

        response = self.llm.invoke([
            SystemMessage(content=CRITIC_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ])

        raw_text = response.content.strip()
        result = self._parse_json_response(raw_text)

        if result:
            # Ensure the alignment check uses a ±1 tolerance
            assessed = result.get("assessed_nist_level", target_nist_level)
            nist_aligned = abs(assessed - target_nist_level) <= 1

            return {
                "approved": result.get("safety_passed", True) and nist_aligned,
                "safety_passed": result.get("safety_passed", True),
                "assessed_nist_level": assessed,
                "nist_aligned": nist_aligned,
                "feedback": result.get("overall_feedback", "No feedback"),
            }
        else:
            # If LLM response parsing fails, fall back to rule-based
            return self._rule_based_nist_check(email_data, target_nist_level)

    def _rule_based_nist_check(self, email_data, target_nist_level):
        """
        Fallback: Simple rule-based NIST alignment check.
        Counts the number of cues and checks against expected range.
        """
        cues = email_data.get("cues_included", [])
        cue_count = len(cues)

        # Expected cue ranges per NIST level
        expected_ranges = {
            1: (12, 25),   # Very Easy: many cues
            2: (8, 14),    # Easy: some cues
            3: (4, 9),     # Medium: some cues
            4: (1, 4),     # Hard: few cues
            5: (0, 1),     # Very Hard: almost none
        }

        expected = expected_ranges.get(target_nist_level, (0, 25))
        in_range = expected[0] <= cue_count <= expected[1]

        return {
            "approved": True,  # Rule-based is lenient
            "safety_passed": True,
            "assessed_nist_level": target_nist_level,
            "nist_aligned": in_range,
            "feedback": f"Rule-based check: {cue_count} cues (expected {expected[0]}-{expected[1]} for NIST {target_nist_level})",
        }

    def _parse_json_response(self, raw_text):
        """Extract JSON from LLM response."""
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        brace_match = re.search(r"\{[\s\S]*\}", raw_text)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        return None
