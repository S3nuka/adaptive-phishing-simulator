"""
============================================================
Adaptive Phishing Simulator - Phishing Email Parser
============================================================
Parses the Kaggle Phishing Email CSV into a clean JSON format
for RAG ingestion.

Processing pipeline:
1. Filter only phishing emails (Email Type == "Phishing Email")
2. Sanitize all real URLs/IPs → [MALICIOUS_LINK_HERE]
3. Extract subject line if embedded in the text
4. Remove duplicates
5. Save to data/processed/phish_clean.json

Usage:
    python -m src.data_pipeline.phishing_parser
    # Or import:
    from src.data_pipeline.phishing_parser import parse_phishing
    df = parse_phishing()
"""

import hashlib
import json
import os
import re
import sys
import io

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR

# --- Configuration ---
PHISHING_RAW_PATH = os.path.join(DATA_RAW_DIR, "Phishing_Email.csv")
PHISHING_CLEAN_PATH = os.path.join(DATA_PROCESSED_DIR, "phish_clean.json")

# Maximum phishing emails to keep
MAX_PHISHING = 3000

# Minimum text length to keep
MIN_TEXT_LENGTH = 80


def _sanitize_text(text):
    """
    Replace all real URLs, IPs, and potentially dangerous content
    with safe placeholder tags.

    This is CRITICAL for safety — we must never store real malicious
    URLs in our training data.
    """
    if not isinstance(text, str):
        return ""

    # Replace full URLs (http/https/ftp)
    text = re.sub(
        r'https?://[^\s\]\)\"\'\<\>]+',
        '[MALICIOUS_LINK_HERE]',
        text
    )
    text = re.sub(
        r'ftp://[^\s\]\)\"\'\<\>]+',
        '[MALICIOUS_LINK_HERE]',
        text
    )

    # Replace www. URLs without protocol
    text = re.sub(
        r'www\.[^\s\]\)\"\'\<\>]+',
        '[MALICIOUS_LINK_HERE]',
        text
    )

    # Replace IP addresses (but not common safe ones)
    text = re.sub(
        r'\b(?!127\.0\.0\.1|0\.0\.0\.0|192\.168\.|10\.)\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
        '[SAFE_IP_PLACEHOLDER]',
        text
    )

    # Replace email-like addresses that look suspicious
    # (keep @enron.com and common legit domains)
    text = re.sub(
        r'\b[A-Za-z0-9._%+-]+@(?!enron\.com|gmail\.com|outlook\.com|yahoo\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        '[SANITIZED_EMAIL]',
        text
    )

    # Replace executable file references
    text = re.sub(
        r'\b\S+\.(exe|bat|cmd|ps1|vbs|js|scr|pif|msi)\b',
        '[SANITIZED_FILE]',
        text,
        flags=re.IGNORECASE
    )

    return text


def _extract_subject(text):
    """
    Try to extract a subject line from the email text.
    Many phishing emails in the dataset have subject embedded.
    """
    # Check for explicit Subject: header
    subject_match = re.match(r'^subject\s*:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if subject_match:
        return subject_match.group(1).strip(), text[subject_match.end():].strip()

    # Check for Re: or Fwd: patterns at the start
    re_match = re.match(r'^((?:re|fwd|fw)\s*:\s*.+?)(?:\n|$)', text, re.IGNORECASE)
    if re_match:
        return re_match.group(1).strip(), text[re_match.end():].strip()

    # No subject found — use first line if it's short enough
    first_line = text.split('\n')[0].strip()
    if len(first_line) < 100 and len(first_line) > 5:
        return first_line, text[len(first_line):].strip()

    return "", text


def _classify_cialdini(text):
    """
    Heuristic classification of the primary Cialdini influence
    principle based on keyword matching.

    This provides an approximate label — the NIST Labeler LLM
    will refine these later.
    """
    text_lower = text.lower()

    # Keyword patterns for each principle
    patterns = {
        "Authority": [
            r'\b(ceo|director|manager|admin|it department|security team|compliance|official|federal|irs|government|police|legal)\b',
            r'\b(required by|mandated|policy|regulation|authorized|executive)\b',
        ],
        "Scarcity": [
            r'\b(urgent|immediate|expires?|limited time|act now|deadline|last chance|hurry|within \d+ hours?|account.*suspend|account.*clos|final notice)\b',
        ],
        "Social_Proof": [
            r'\b(everyone|colleagues|team members|already completed|other employees|join \d+|million users|most people)\b',
        ],
        "Reciprocity": [
            r'\b(free|gift|reward|bonus|complimentary|no cost|congratulations|you.ve won|prize|inheritance|lottery)\b',
        ],
        "Commitment": [
            r'\b(confirm|verify|update your|re-verify|validate|step \d|continue|complete your|pending)\b',
        ],
        "Liking": [
            r'\b(friend|dear|hi there|hey|personal|just for you|special|exclusive for you|we love|thank you for being)\b',
        ],
    }

    scores = {}
    for principle, keyword_patterns in patterns.items():
        score = 0
        for pattern in keyword_patterns:
            matches = re.findall(pattern, text_lower)
            score += len(matches)
        scores[principle] = score

    # Return the principle with highest score, default to Authority
    if max(scores.values()) == 0:
        return "Authority"

    return max(scores, key=scores.get)


def _estimate_nist_level(text):
    """
    Heuristic estimate of NIST Phish Scale difficulty level.
    Counts observable cues (red flags) in the email.

    More cues = easier to detect = lower NIST level.
    """
    text_lower = text.lower()
    cue_count = 0

    # Cue detection patterns
    cue_checks = [
        # Grammar/spelling issues
        (r'[A-Z]{5,}', "excessive caps"),
        (r'!!!|!!|\?\?\?', "excessive punctuation"),
        (r'\$\$\$|\$\d{3,}', "monetary amounts"),

        # Urgency indicators
        (r'\burgent\b|\bimmediately\b|\basap\b', "urgency language"),
        (r'\bact now\b|\bhurry\b|\blimited time\b', "pressure tactics"),

        # Suspicious elements
        (r'click here|click below|click the link', "click instruction"),
        (r'verify your|confirm your|update your', "credential request"),
        (r'password|ssn|social security|credit card|bank account', "sensitive data request"),

        # Generic addressing
        (r'dear customer|dear user|dear member|dear sir|dear madam', "generic greeting"),
        (r'valued customer|account holder', "impersonal address"),

        # Threat language
        (r'suspend|terminat|delet|block|restrict|lock', "threat language"),
        (r'unauthorized|illegal|violation', "scare tactics"),

        # Too-good-to-be-true
        (r'won|winner|lottery|million dollars|inheritance', "lottery/prize claim"),
        (r'free|no cost|complimentary', "free offer"),

        # Formatting
        (r'MALICIOUS_LINK_HERE', "suspicious link"),
    ]

    for pattern, _ in cue_checks:
        if re.search(pattern, text_lower if 'MALICIOUS' not in pattern else text):
            cue_count += 1

    # Map cue count to NIST level
    if cue_count >= 10:
        return 1  # Very Easy — many obvious cues
    elif cue_count >= 7:
        return 2  # Easy
    elif cue_count >= 4:
        return 3  # Medium
    elif cue_count >= 2:
        return 4  # Hard
    else:
        return 5  # Very Hard — few detectable cues


def parse_phishing(raw_path=None, output_path=None, max_emails=None, seed=42):
    """
    Parse the Phishing Email CSV into clean JSON.

    Args:
        raw_path: Path to Phishing_Email.csv
        output_path: Output JSON path
        max_emails: Max phishing emails to keep
        seed: Random seed for sampling

    Returns:
        List of cleaned phishing email dicts
    """
    raw_path = raw_path or PHISHING_RAW_PATH
    output_path = output_path or PHISHING_CLEAN_PATH
    max_emails = max_emails or MAX_PHISHING

    print(f"\n[i] Parsing phishing emails from: {raw_path}")

    # --- Step 1: Load and filter phishing only ---
    print("\n[1/5] Loading CSV...")
    df = pd.read_csv(raw_path)
    print(f"    Total rows: {len(df):,}")
    print(f"    Label distribution: {df['Email Type'].value_counts().to_dict()}")

    # Keep only phishing emails
    phishing_df = df[df['Email Type'] == 'Phishing Email'].copy()
    print(f"    Phishing emails: {len(phishing_df):,}")

    # --- Step 2: Clean and sanitize ---
    print("\n[2/5] Sanitizing emails (removing real URLs/IPs)...")

    cleaned_emails = []
    seen_hashes = set()
    skipped_short = 0
    skipped_dupe = 0

    for idx, row in phishing_df.iterrows():
        raw_text = row['Email Text']

        if not isinstance(raw_text, str) or len(raw_text.strip()) < MIN_TEXT_LENGTH:
            skipped_short += 1
            continue

        # Sanitize dangerous content
        sanitized_text = _sanitize_text(raw_text)

        # Extract subject
        subject, body = _extract_subject(sanitized_text)

        if len(body.strip()) < MIN_TEXT_LENGTH:
            skipped_short += 1
            continue

        # Deduplicate
        content_hash = hashlib.md5(body[:500].lower().encode()).hexdigest()
        if content_hash in seen_hashes:
            skipped_dupe += 1
            continue
        seen_hashes.add(content_hash)

        cleaned_emails.append({
            "subject": subject,
            "body": body.strip(),
            "raw_length": len(raw_text),
        })

    print(f"    Cleaned: {len(cleaned_emails):,}")
    print(f"    Skipped (short): {skipped_short:,}")
    print(f"    Skipped (dupe): {skipped_dupe:,}")

    # --- Step 3: Sample ---
    print(f"\n[3/5] Sampling {min(max_emails, len(cleaned_emails))} emails...")

    if len(cleaned_emails) > max_emails:
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(cleaned_emails), size=max_emails, replace=False)
        cleaned_emails = [cleaned_emails[i] for i in sorted(indices)]

    # --- Step 4: Add metadata (Cialdini + NIST heuristic) ---
    print("[4/5] Classifying Cialdini principles and NIST levels...")

    final_emails = []
    nist_dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    cialdini_dist = {}

    for i, email_data in enumerate(cleaned_emails):
        full_text = f"{email_data['subject']} {email_data['body']}"

        # Classify
        principle = _classify_cialdini(full_text)
        nist_level = _estimate_nist_level(full_text)

        # Count cues for metadata
        nist_dist[nist_level] += 1
        cialdini_dist[principle] = cialdini_dist.get(principle, 0) + 1

        final_emails.append({
            "id": f"phish_{i:05d}",
            "subject": email_data["subject"],
            "body": email_data["body"],
            "type": "phishing",
            "metadata": {
                "cialdini_principle": principle,
                "nist_level": nist_level,
                "attack_vector": "email",
                "cue_count": sum(1 for p, _ in [
                    (r'urgent|immediate', ""),
                    (r'click here|click below', ""),
                    (r'verify|confirm|update', ""),
                    (r'MALICIOUS_LINK_HERE', ""),
                ] if re.search(p, full_text, re.IGNORECASE)),
            },
        })

    # --- Step 5: Save ---
    print(f"\n[5/5] Saving to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_emails, f, indent=2, ensure_ascii=False)

    print(f"\n[✓] Phishing parsing complete!")
    print(f"    Output: {output_path}")
    print(f"    Emails: {len(final_emails):,}")
    print(f"\n    NIST Level Distribution:")
    for level in sorted(nist_dist.keys()):
        pct = nist_dist[level] / len(final_emails) * 100
        print(f"      Level {level}: {nist_dist[level]:,} ({pct:.1f}%)")
    print(f"\n    Cialdini Principle Distribution:")
    for principle, count in sorted(cialdini_dist.items(), key=lambda x: -x[1]):
        pct = count / len(final_emails) * 100
        print(f"      {principle}: {count:,} ({pct:.1f}%)")

    return final_emails


if __name__ == "__main__":
    parse_phishing()
