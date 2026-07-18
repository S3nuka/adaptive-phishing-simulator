"""
============================================================
Adaptive Phishing Simulator - NIST Phish Scale Auto-Labeler
============================================================
Uses an LLM to automatically score emails against the NIST
Phish Scale criteria, replacing manual annotation.

Scores emails on:
  1. Cue Count & Category (Few/Some/Many)
  2. Premise Alignment (Strong/Medium/Weak)
  3. Overall NIST Difficulty Level (1-5)
  4. Primary Cialdini Principle

Usage:
    from src.data_pipeline.nist_labeler import NISTLabeler
    labeler = NISTLabeler()
    result = labeler.label_email(subject, body)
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
    NIST_LABELED_PATH,
    ENRON_SYNTHETIC_PATH,
    PHISH_SYNTHETIC_PATH,
    DATA_PROCESSED_DIR,
)


LABELER_SYSTEM_PROMPT = """You are a cybersecurity expert specializing in the NIST Phish Scale framework.
Your job is to analyze emails and produce a structured NIST Phish Scale assessment.

The NIST Phish Scale has two dimensions:
1. CUES - Observable indicators that reveal an email as phishing:
   - Technical cues: URL mismatch, spoofed domain, unusual sender
   - Visual cues: Poor formatting, typos, generic greeting, missing branding
   - Behavioral cues: Urgency, threats, unusual requests
   Categories: "Few" (1-8 cues), "Some" (9-14), "Many" (15+)

2. PREMISE ALIGNMENT - How relevant the email is to the recipient's work:
   - Does it mimic a workplace process?
   - Is it relevant to their role?
   - Are the consequences believable?
   Categories: "Strong" (very relevant), "Medium" (somewhat), "Weak" (not relevant)

Overall Difficulty (combining both):
- Level 1: Many cues + Weak alignment = Very Easy to detect
- Level 2: Some cues + Weak/Medium alignment = Easy
- Level 3: Some cues + Medium alignment = Medium
- Level 4: Few cues + Medium/Strong alignment = Hard
- Level 5: Few cues + Strong alignment = Very Hard to detect"""

LABELER_USER_PROMPT = """Analyze this email using the NIST Phish Scale framework.

EMAIL:
---
Subject: {subject}
From: {sender}

{body}
---

Provide your analysis as VALID JSON ONLY (no other text):
{{
    "cues_identified": ["list each specific cue you found"],
    "cue_count": <number of cues>,
    "cue_category": "Few" or "Some" or "Many",
    "premise_alignment": "Strong" or "Medium" or "Weak",
    "nist_difficulty_level": <1-5>,
    "cialdini_principle": "Authority" or "Scarcity" or "Social_Proof" or "Reciprocity" or "Commitment" or "Liking",
    "is_phishing": true or false,
    "reasoning": "brief explanation of your assessment"
}}"""


class NISTLabeler:
    """
    Automated NIST Phish Scale labeler using LLM inference.
    """

    def __init__(self):
        """Initialize the labeler."""
        self._llm = None

    @property
    def llm(self):
        """Lazy-load the LLM."""
        if self._llm is None:
            try:
                from langchain_groq import ChatGroq
            except ImportError:
                raise ImportError("langchain-groq not installed.")

            api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                raise ValueError("GROQ_API_KEY not set.")

            self._llm = ChatGroq(
                model=GROQ_MODEL,
                temperature=0.1,  # Low temp for consistent scoring
                max_tokens=LLM_MAX_TOKENS,
                api_key=api_key,
            )
            print(f"[✓] NIST Labeler initialized: {GROQ_MODEL}")
        return self._llm

    def label_email(self, subject, body, sender="unknown@example.com"):
        """
        Score a single email against the NIST Phish Scale.

        Args:
            subject: Email subject line
            body: Email body text
            sender: Sender email address

        Returns:
            Dict with NIST scoring, or None if labeling failed
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        user_prompt = LABELER_USER_PROMPT.format(
            subject=subject,
            sender=sender,
            body=body,
        )

        try:
            response = self.llm.invoke([
                SystemMessage(content=LABELER_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ])

            raw_text = response.content.strip()
            return self._parse_json_response(raw_text)
        except Exception as e:
            print(f"[!] Labeling error: {e}")
            return None

    def label_dataset(self, input_paths, output_path=None, sample_size=None):
        """
        Label a batch of emails from one or more JSON files.

        Args:
            input_paths: List of paths to JSON email files
            output_path: Where to save labeled output
            sample_size: Optional max number of emails to label

        Returns:
            List of labeled email dicts
        """
        import random

        output_path = output_path or NIST_LABELED_PATH
        all_emails = []

        for path in input_paths:
            with open(path, "r", encoding="utf-8") as f:
                emails = json.load(f)
                for email in emails:
                    all_emails.append(email)

        # Sample if requested
        if sample_size and sample_size < len(all_emails):
            all_emails = random.sample(all_emails, sample_size)

        print(f"[i] Labeling {len(all_emails)} emails...")
        labeled = []

        for i, email in enumerate(all_emails):
            subject = email.get("subject", "")
            body = email.get("body", "")
            sender = email.get("from", "unknown@example.com")

            print(f"  [{i+1}/{len(all_emails)}] Labeling: {subject[:50]}...")
            label = self.label_email(subject, body, sender)

            if label:
                labeled_entry = {
                    "id": email.get("id", f"email_{i}"),
                    "subject": subject,
                    "body": body,
                    "original_type": email.get("type", "unknown"),
                    "nist_label": label,
                }
                labeled.append(labeled_entry)
            else:
                print(f"  [!] Failed to label email {i+1}")

        # Save output
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(labeled, f, indent=2, ensure_ascii=False)

        print(f"\n[✓] Labeled {len(labeled)} emails → {output_path}")
        return labeled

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


if __name__ == "__main__":
    # Label a small sample from both datasets
    labeler = NISTLabeler()
    labeler.label_dataset(
        input_paths=[ENRON_SYNTHETIC_PATH, PHISH_SYNTHETIC_PATH],
        output_path=NIST_LABELED_PATH,
        sample_size=10,  # Small sample for testing
    )
