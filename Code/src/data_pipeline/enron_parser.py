"""
============================================================
Adaptive Phishing Simulator - Enron Email Parser
============================================================
Parses the Kaggle Enron email CSV (517K raw emails) into a
clean JSON format for RAG ingestion.

Processing pipeline:
1. Parse raw email text → extract From, To, Subject, Body
2. Remove duplicates (by Subject + Body hash)
3. Remove very short replies ("Ok", "Thanks", etc.)
4. Remove forwarded/chain emails
5. Save clean data to data/processed/enron_clean.json

Usage:
    python -m src.data_pipeline.enron_parser
    # Or import:
    from src.data_pipeline.enron_parser import parse_enron
    df = parse_enron()
"""

import email
import hashlib
import json
import os
import re
import sys
import io
from email import policy

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR

# --- Configuration ---
ENRON_RAW_PATH = os.path.join(DATA_RAW_DIR, "emails.csv")
ENRON_CLEAN_PATH = os.path.join(DATA_PROCESSED_DIR, "enron_clean.json")

# Minimum body length (characters) to keep an email
MIN_BODY_LENGTH = 50

# Maximum emails to keep (for manageable RAG store)
MAX_EMAILS = 5000

# Short replies to filter out
SHORT_REPLY_PATTERNS = [
    r"^(ok|okay|yes|no|sure|thanks|thank you|thx|np|done|agreed|sounds good|great|perfect|noted|will do|got it)[\.\!\?]?$",
]


def _parse_raw_email(raw_message):
    """
    Parse a raw email string into structured fields.

    Args:
        raw_message: Raw email text with headers

    Returns:
        Dict with from, to, subject, body, date or None if parsing fails
    """
    try:
        msg = email.message_from_string(raw_message, policy=policy.default)

        # Extract fields
        from_addr = msg.get("From", "").strip()
        to_addr = msg.get("To", "").strip()
        subject = msg.get("Subject", "").strip()
        date = msg.get("Date", "").strip()

        # Extract body
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        body = payload.decode("utf-8", errors="replace")
                    break
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                body = payload.decode("utf-8", errors="replace")
            else:
                # Fallback: get_payload without decode
                body = msg.get_payload() or ""

        # Clean the body
        body = _clean_body(body)

        if not body or not from_addr:
            return None

        return {
            "from": from_addr,
            "to": to_addr,
            "subject": subject,
            "body": body,
            "date": date,
        }

    except Exception:
        return None


def _clean_body(body):
    """
    Clean email body text.
    - Remove forwarded message headers
    - Remove email signatures
    - Remove excessive whitespace
    - Strip reply chains (lines starting with >)
    """
    if not body:
        return ""

    lines = body.split("\n")
    cleaned_lines = []

    for line in lines:
        # Skip forwarded message markers
        if re.match(r"^-{3,}\s*(Forwarded|Original Message)", line, re.IGNORECASE):
            break  # Stop at forwarded content

        # Skip reply chain lines
        if line.strip().startswith(">"):
            continue

        # Skip common signature markers
        if re.match(r"^_{3,}$|^-{3,}$", line.strip()):
            # Could be a signature separator - check if near end
            if len(cleaned_lines) > 5:
                break

        cleaned_lines.append(line)

    body = "\n".join(cleaned_lines)

    # Remove excessive whitespace
    body = re.sub(r"\n{3,}", "\n\n", body)
    body = body.strip()

    return body


def _is_short_reply(body):
    """Check if the email body is just a short reply."""
    stripped = body.strip().lower()

    # Check length
    if len(stripped) < MIN_BODY_LENGTH:
        return True

    # Check against patterns
    for pattern in SHORT_REPLY_PATTERNS:
        if re.match(pattern, stripped, re.IGNORECASE):
            return True

    return False


def _compute_hash(subject, body):
    """Compute a hash for deduplication."""
    text = f"{subject.lower().strip()}|||{body.lower().strip()[:500]}"
    return hashlib.md5(text.encode()).hexdigest()


def parse_enron(raw_path=None, output_path=None, max_emails=None, sample_seed=42):
    """
    Parse the Enron CSV into clean JSON.

    Args:
        raw_path: Path to emails.csv
        output_path: Output JSON path
        max_emails: Max emails to keep
        sample_seed: Random seed for sampling

    Returns:
        List of cleaned email dicts
    """
    raw_path = raw_path or ENRON_RAW_PATH
    output_path = output_path or ENRON_CLEAN_PATH
    max_emails = max_emails or MAX_EMAILS

    print(f"\n[i] Parsing Enron emails from: {raw_path}")
    print(f"    Target: {max_emails} clean emails")

    # --- Step 1: Load and parse raw emails ---
    print("\n[1/5] Loading CSV (this may take a moment for 517K rows)...")

    parsed_emails = []
    seen_hashes = set()
    total_rows = 0
    skipped_parse = 0
    skipped_short = 0
    skipped_dupe = 0

    # Process in chunks to manage memory (1.4GB CSV)
    # Early stop: collect 3x target for sampling diversity, then stop
    early_stop_target = max_emails * 3
    stopped_early = False

    for chunk in pd.read_csv(raw_path, chunksize=10000):
        if stopped_early:
            break
        for _, row in chunk.iterrows():
            total_rows += 1

            raw_msg = row.get("message", "")
            if not isinstance(raw_msg, str) or len(raw_msg) < 50:
                skipped_parse += 1
                continue

            # Parse the raw email
            parsed = _parse_raw_email(raw_msg)
            if parsed is None:
                skipped_parse += 1
                continue

            # Filter short replies
            if _is_short_reply(parsed["body"]):
                skipped_short += 1
                continue

            # Deduplicate
            content_hash = _compute_hash(parsed["subject"], parsed["body"])
            if content_hash in seen_hashes:
                skipped_dupe += 1
                continue
            seen_hashes.add(content_hash)

            parsed_emails.append(parsed)

            # Early stop check
            if len(parsed_emails) >= early_stop_target:
                print(f"    Early stop: collected {len(parsed_emails):,} clean emails (target: {max_emails})")
                stopped_early = True
                break

            # Progress update
            if total_rows % 50000 == 0:
                print(f"    Processed {total_rows:,} rows -> {len(parsed_emails):,} clean emails")

    print(f"\n[2/5] Parsing complete:")
    print(f"    Total rows:     {total_rows:,}")
    print(f"    Parse failures: {skipped_parse:,}")
    print(f"    Short replies:  {skipped_short:,}")
    print(f"    Duplicates:     {skipped_dupe:,}")
    print(f"    Clean emails:   {len(parsed_emails):,}")

    # --- Step 3: Sample down to max_emails ---
    print(f"\n[3/5] Sampling {max_emails} emails from {len(parsed_emails):,}...")

    if len(parsed_emails) > max_emails:
        rng = np.random.RandomState(sample_seed)
        indices = rng.choice(len(parsed_emails), size=max_emails, replace=False)
        parsed_emails = [parsed_emails[i] for i in sorted(indices)]

    # --- Step 4: Add IDs and metadata ---
    print("[4/5] Adding IDs and metadata...")

    final_emails = []
    for i, email_data in enumerate(parsed_emails):
        # Extract department from email path if possible
        from_addr = email_data["from"]
        department = "General"
        if "enron.com" in from_addr.lower():
            # Try to infer department from username
            username = from_addr.split("@")[0].split(".")[-1] if "@" in from_addr else ""
            department = "Enron Corp"

        final_emails.append({
            "id": f"enron_{i:05d}",
            "from": from_addr,
            "to": email_data["to"],
            "subject": email_data["subject"],
            "body": email_data["body"],
            "date": email_data["date"],
            "department": department,
            "type": "legitimate",
        })

    # --- Step 5: Save to JSON ---
    print(f"[5/5] Saving to: {output_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_emails, f, indent=2, ensure_ascii=False)

    print(f"\n[✓] Enron parsing complete!")
    print(f"    Output: {output_path}")
    print(f"    Emails: {len(final_emails):,}")

    # Print some stats
    subjects = [e["subject"] for e in final_emails if e["subject"]]
    avg_body_len = np.mean([len(e["body"]) for e in final_emails])
    print(f"    Avg body length: {avg_body_len:.0f} chars")
    print(f"    With subject: {len(subjects):,} / {len(final_emails):,}")

    return final_emails


if __name__ == "__main__":
    parse_enron()
