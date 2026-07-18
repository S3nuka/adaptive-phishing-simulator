"""
============================================================
NIST Labeled Dataset Builder
============================================================
Phase 1C requirement: Sample 500 emails (250 Enron + 250 Phishing)
and label each with NIST difficulty score and Cialdini principle.

Uses heuristic-based labeling for speed and reproducibility.
The LLM-based labeler (nist_labeler.py) is available for 
higher-quality labeling when API budget allows.

Output: data/processed/nist_labeled.json
"""

import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    ENRON_CLEAN_PATH,
    PHISH_CLEAN_PATH,
    NIST_LABELED_PATH,
    CIALDINI_PRINCIPLES,
)


def count_phishing_cues(subject, body):
    """
    Count observable phishing cues in an email using NIST Phish Scale methodology.
    
    Cue categories:
    - Technical: suspicious URLs, domains, IPs
    - Visual: typos, poor formatting, generic greetings
    - Behavioral: urgency, threats, unusual requests
    
    Returns:
        Tuple of (cue_count, cue_list)
    """
    cues = []
    text = f"{subject} {body}".lower()
    
    # --- Technical Cues ---
    if re.search(r'\[MALICIOUS_LINK_HERE\]|\[SAFE_LINK_PLACEHOLDER\]', body, re.IGNORECASE):
        cues.append("suspicious_link_placeholder")
    if re.search(r'@(?:gmail|yahoo|hotmail|outlook)\.\w+', body):
        cues.append("free_email_provider_sender")
    if re.search(r'\b(?:click here|click below|click this)\b', text):
        cues.append("click_here_language")
    if re.search(r'http[s]?://', body):
        cues.append("embedded_url")
    
    # --- Visual Cues ---
    if re.search(r'!!+|\?\?+', subject):
        cues.append("excessive_punctuation")
    if subject.isupper() and len(subject) > 10:
        cues.append("all_caps_subject")
    if re.search(r'dear (?:customer|user|member|valued|sir|madam|friend)', text):
        cues.append("generic_greeting")
    if re.search(r'[A-Z]{5,}', subject):
        cues.append("uppercase_words_in_subject")
    
    # Typo/grammar indicators (simplified)
    typo_patterns = [r'\b(recieve|seperate|definately|acheive|occured|accomodate)\b',
                     r'\b(ur|u r|plz|pls|asap)\b']
    for pattern in typo_patterns:
        if re.search(pattern, text):
            cues.append("spelling_grammar_error")
            break
    
    # --- Behavioral Cues ---
    if re.search(r'\b(urgent|immediately|right away|asap|act now|time.sensitive)\b', text):
        cues.append("urgency_language")
    if re.search(r'\b(expire|expir|deadline|last chance|limited time|only.*left)\b', text):
        cues.append("scarcity_pressure")
    if re.search(r'\b(suspend|terminat|deactivat|lock|block|restrict)\b', text):
        cues.append("threat_of_consequence")
    if re.search(r'\b(verify|confirm|validate|update).*(account|password|identity|information)\b', text):
        cues.append("credential_request")
    if re.search(r'\b(congratulat|winner|won|selected|reward|prize|bonus)\b', text):
        cues.append("reward_bait")
    if re.search(r'\b(confiden|private|do not share|personal)\b', text):
        cues.append("confidentiality_pressure")
    if re.search(r'\b(wire|transfer|payment|invoice|transaction|bank)\b', text):
        cues.append("financial_request")
    if re.search(r'\b(attached|attachment|see attached|open the)\b', text):
        cues.append("attachment_reference")
    if re.search(r'\b(ceo|director|management|executive|president|chairman)\b', text):
        cues.append("authority_impersonation")
    if re.search(r'\b(everyone|colleagues|team|department|most people|majority)\b', text):
        cues.append("social_proof_language")
    
    return len(cues), cues


def detect_cialdini_principle(subject, body, existing_principle=None):
    """
    Detect the primary Cialdini influence principle in an email.
    Returns the most likely principle based on keyword analysis.
    """
    if existing_principle and existing_principle in CIALDINI_PRINCIPLES:
        return existing_principle
    
    text = f"{subject} {body}".lower()
    
    scores = {
        "Authority": 0,
        "Scarcity": 0,
        "Social_Proof": 0,
        "Reciprocity": 0,
        "Commitment": 0,
        "Liking": 0,
    }
    
    # Authority signals
    if re.search(r'\b(ceo|director|manager|executive|management|admin|compliance|legal|official)\b', text):
        scores["Authority"] += 3
    if re.search(r'\b(require|mandatory|must|order|instruct|directive)\b', text):
        scores["Authority"] += 2
    
    # Scarcity signals
    if re.search(r'\b(urgent|limited|expire|deadline|last chance|only.*left|hurry|act now)\b', text):
        scores["Scarcity"] += 3
    if re.search(r'\b(time.sensitive|don.t miss|running out|final notice)\b', text):
        scores["Scarcity"] += 2
    
    # Social Proof signals
    if re.search(r'\b(everyone|colleagues|team|department|most people|majority|others have)\b', text):
        scores["Social_Proof"] += 3
    if re.search(r'\b(\d+%|popular|trending|recommended by)\b', text):
        scores["Social_Proof"] += 2
    
    # Reciprocity signals
    if re.search(r'\b(free|gift|bonus|reward|complimentary|thank you|appreciation)\b', text):
        scores["Reciprocity"] += 3
    if re.search(r'\b(exclusive|special offer|just for you|selected)\b', text):
        scores["Reciprocity"] += 2
    
    # Commitment signals
    if re.search(r'\b(follow.up|continuation|as discussed|previously|you agreed|next step)\b', text):
        scores["Commitment"] += 3
    if re.search(r'\b(complete|finish|finalize|pending|step \d)\b', text):
        scores["Commitment"] += 2
    
    # Liking signals
    if re.search(r'\b(friend|colleague|hey|hi there|personal|thought you|might like)\b', text):
        scores["Liking"] += 3
    if re.search(r'\b(similar|share|connect|enjoy|love)\b', text):
        scores["Liking"] += 2
    
    # Return highest scoring principle, or random if tie/none
    max_score = max(scores.values())
    if max_score == 0:
        return random.choice(CIALDINI_PRINCIPLES)
    
    top_principles = [p for p, s in scores.items() if s == max_score]
    return random.choice(top_principles)


def compute_nist_level(cue_count, is_phishing):
    """
    Map cue count to NIST difficulty level.
    
    NIST Phish Scale logic:
    - More cues = Easier to detect = Lower NIST level
    - Fewer cues = Harder to detect = Higher NIST level
    
    For legitimate emails (non-phishing), assign level 0 (not applicable)
    or a "false positive difficulty" score.
    """
    if not is_phishing:
        # Legitimate emails: how likely is a user to INCORRECTLY flag them?
        # Few phishing-like cues = easy to correctly identify as legitimate (level 1)
        # Many phishing-like cues = hard to correctly identify as legitimate (level 5)
        if cue_count >= 6:
            return 5  # Looks very suspicious even though legitimate
        elif cue_count >= 4:
            return 4
        elif cue_count >= 2:
            return 3
        elif cue_count >= 1:
            return 2
        else:
            return 1  # Obviously legitimate
    else:
        # Phishing emails: how hard to detect as phishing?
        if cue_count >= 12:
            return 1  # Very easy - tons of red flags
        elif cue_count >= 8:
            return 2  # Easy
        elif cue_count >= 5:
            return 3  # Medium
        elif cue_count >= 2:
            return 4  # Hard
        else:
            return 5  # Very hard - almost no cues


def build_nist_labeled_dataset(
    enron_path=None,
    phish_path=None,
    output_path=None,
    sample_per_source=250,
    seed=42,
):
    """
    Build the NIST labeled dataset by sampling from both sources.
    
    Phase 1C requirement:
    - Sample 500 emails total (250 Enron + 250 Phishing)
    - Label each with NIST score (1-5) and Cialdini principle
    - Save to data/processed/nist_labeled.json
    """
    random.seed(seed)
    
    enron_path = enron_path or ENRON_CLEAN_PATH
    phish_path = phish_path or PHISH_CLEAN_PATH
    output_path = output_path or NIST_LABELED_PATH
    
    print("=" * 60)
    print("  NIST LABELED DATASET BUILDER")
    print("  Phase 1C: 500 emails with NIST + Cialdini labels")
    print("=" * 60)
    
    labeled_dataset = []
    
    # --- Process Enron (Legitimate) emails ---
    print(f"\n[i] Loading Enron emails from: {enron_path}")
    with open(enron_path, "r", encoding="utf-8") as f:
        enron_data = json.load(f)
    
    enron_sample = random.sample(enron_data, min(sample_per_source, len(enron_data)))
    print(f"[i] Sampled {len(enron_sample)} Enron emails")
    
    for i, email in enumerate(enron_sample):
        subject = email.get("subject", "")
        body = email.get("body", "")
        
        cue_count, cue_list = count_phishing_cues(subject, body)
        nist_level = compute_nist_level(cue_count, is_phishing=False)
        principle = detect_cialdini_principle(subject, body)
        
        labeled_entry = {
            "id": f"enron_{email.get('id', i)}",
            "source": "enron",
            "is_phishing": False,
            "subject": subject,
            "body": body[:2000],  # Truncate very long emails
            "from": email.get("from", "unknown"),
            "nist_label": {
                "nist_difficulty_level": nist_level,
                "cue_count": cue_count,
                "cue_category": "Many" if cue_count >= 15 else ("Some" if cue_count >= 9 else "Few"),
                "cues_identified": cue_list,
                "cialdini_principle": principle,
                "premise_alignment": "Strong",  # Legitimate Enron = strong workplace alignment
                "is_phishing": False,
                "reasoning": f"Legitimate corporate email with {cue_count} phishing-like surface cues"
            }
        }
        labeled_dataset.append(labeled_entry)
    
    print(f"[OK] Labeled {len(enron_sample)} Enron emails")
    
    # --- Process Phishing emails ---
    print(f"\n[i] Loading Phishing emails from: {phish_path}")
    with open(phish_path, "r", encoding="utf-8") as f:
        phish_data = json.load(f)
    
    phish_sample = random.sample(phish_data, min(sample_per_source, len(phish_data)))
    print(f"[i] Sampled {len(phish_sample)} phishing emails")
    
    for i, email in enumerate(phish_sample):
        subject = email.get("subject", "")
        body = email.get("body", "")
        existing_meta = email.get("metadata", {})
        
        cue_count, cue_list = count_phishing_cues(subject, body)
        
        # Use existing NIST level if available, otherwise compute
        existing_nist = existing_meta.get("nist_level")
        if existing_nist and 1 <= existing_nist <= 5:
            nist_level = existing_nist
        else:
            nist_level = compute_nist_level(cue_count, is_phishing=True)
        
        # Use existing principle if available
        existing_principle = existing_meta.get("cialdini_principle")
        principle = detect_cialdini_principle(subject, body, existing_principle)
        
        # Determine premise alignment from cue count
        if cue_count <= 3:
            premise = "Strong"
        elif cue_count <= 8:
            premise = "Medium"
        else:
            premise = "Weak"
        
        labeled_entry = {
            "id": f"phish_{email.get('id', i)}",
            "source": "phishing_pot",
            "is_phishing": True,
            "subject": subject,
            "body": body[:2000],
            "from": email.get("from", "unknown"),
            "nist_label": {
                "nist_difficulty_level": nist_level,
                "cue_count": cue_count,
                "cue_category": "Many" if cue_count >= 15 else ("Some" if cue_count >= 9 else "Few"),
                "cues_identified": cue_list,
                "cialdini_principle": principle,
                "premise_alignment": premise,
                "is_phishing": True,
                "reasoning": f"Phishing email with {cue_count} detectable cues, using {principle} tactic"
            }
        }
        labeled_dataset.append(labeled_entry)
    
    print(f"[OK] Labeled {len(phish_sample)} phishing emails")
    
    # --- Shuffle and save ---
    random.shuffle(labeled_dataset)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(labeled_dataset, f, indent=2, ensure_ascii=False)
    
    # --- Print summary statistics ---
    enron_count = sum(1 for e in labeled_dataset if e["source"] == "enron")
    phish_count = sum(1 for e in labeled_dataset if e["source"] == "phishing_pot")
    
    nist_dist = {}
    principle_dist = {}
    for entry in labeled_dataset:
        level = entry["nist_label"]["nist_difficulty_level"]
        principle = entry["nist_label"]["cialdini_principle"]
        nist_dist[level] = nist_dist.get(level, 0) + 1
        principle_dist[principle] = principle_dist.get(principle, 0) + 1
    
    print(f"\n{'='*60}")
    print(f"  NIST LABELED DATASET COMPLETE")
    print(f"{'='*60}")
    print(f"  Total:    {len(labeled_dataset)} emails")
    print(f"  Enron:    {enron_count} (legitimate)")
    print(f"  Phishing: {phish_count} (malicious)")
    print(f"  Output:   {output_path}")
    print(f"\n  NIST Level Distribution:")
    for level in sorted(nist_dist.keys()):
        bar = "#" * (nist_dist[level] // 5)
        print(f"    Level {level}: {nist_dist[level]:>4} {bar}")
    print(f"\n  Cialdini Principle Distribution:")
    for principle in sorted(principle_dist.keys()):
        bar = "#" * (principle_dist[principle] // 5)
        print(f"    {principle:>15}: {principle_dist[principle]:>4} {bar}")
    print(f"{'='*60}")
    
    return labeled_dataset


if __name__ == "__main__":
    build_nist_labeled_dataset()
