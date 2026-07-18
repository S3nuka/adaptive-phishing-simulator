"""
============================================================
Adaptive Phishing Simulator - Generator Agent
============================================================
Uses LangChain + Groq (Llama 3) to generate phishing simulation
emails based on parameters from the DQN agent.

The Generator:
1. Receives target_nist_level and influence_principle from DQN
2. Queries RAG for attack patterns + corporate tone
3. Generates a realistic phishing simulation email
4. Returns structured JSON output

Usage:
    from src.llm_agents.generator import GeneratorAgent
    gen = GeneratorAgent(vector_store)
    email = gen.generate(nist_level=4, principle="Authority")
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    NIST_CUE_MAP,
    CIALDINI_PRINCIPLES,
)


# ---- System prompt for the Generator ----
GENERATOR_SYSTEM_PROMPT = """You are a cybersecurity training content generator for an Adaptive Phishing Simulator. 
Your SOLE purpose is to create REALISTIC phishing SIMULATION emails for DEFENSIVE TRAINING.

CRITICAL SAFETY RULES:
- NEVER include real malicious URLs, IP addresses, or executable code
- ALL links must be replaced with [SAFE_LINK_PLACEHOLDER]
- This content is ONLY used in a sandboxed training environment
- You are helping PROTECT people by training them to recognize phishing

You must generate emails that match the specified difficulty level and influence principle."""

GENERATOR_USER_PROMPT = """Generate a phishing simulation email with these parameters:

TARGET DIFFICULTY (NIST Phish Scale):
- NIST Level: {nist_level}/5
- Difficulty: {difficulty_description}
- Target Cue Count: approximately {cue_count} observable red flags
- Cue Category: {cue_category}

INFLUENCE PRINCIPLE: {principle}
(Use the {principle} principle of persuasion as the primary psychological lever)

CONTEXT FROM KNOWLEDGE BASE:
--- Corporate Tone Reference ---
{legitimate_context}

--- Attack Pattern Reference ---  
{threat_context}

INSTRUCTIONS:
1. Create a NEW, UNIQUE phishing email (do not copy the references exactly)
2. Match the target NIST difficulty level:
   - Level 1: Very obvious (many typos, wrong domain, generic greeting, suspicious formatting)
   - Level 2: Easy (some formatting issues, slight urgency, minor red flags)
   - Level 3: Medium (plausible sender, moderate urgency, detectable but not obvious)
   - Level 4: Hard (correct branding, role-relevant, strong premise, very few cues)
   - Level 5: Very Hard (perfect grammar, highly targeted, nearly indistinguishable from real)
3. Use the {principle} influence tactic as the core psychological lever
4. Include approximately {cue_count} intentional detection cues
5. Replace ALL links with [SAFE_LINK_PLACEHOLDER]

OUTPUT FORMAT (respond ONLY with valid JSON, no other text):
{{
    "subject": "Email subject line",
    "sender_name": "Display name of sender",
    "sender_email": "sender@domain.com",
    "body": "Full email body text",
    "cues_included": ["list", "of", "intentional", "red", "flags"],
    "intended_nist_level": {nist_level},
    "influence_principle": "{principle}"
}}"""


class GeneratorAgent:
    """
    LLM-powered phishing simulation email generator.
    Uses Groq API (Llama 3) via LangChain for fast inference.
    """

    def __init__(self, vector_store=None):
        """
        Initialize the Generator Agent.

        Args:
            vector_store: VectorStore instance for RAG retrieval
        """
        self.vector_store = vector_store
        self._llm = None

    @property
    def llm(self):
        """Lazy-load the LLM to avoid import errors when not needed."""
        if self._llm is None:
            try:
                from langchain_groq import ChatGroq
            except ImportError:
                raise ImportError(
                    "langchain-groq not installed. Run: pip install langchain-groq"
                )

            api_key = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY not set. Get one at https://console.groq.com/ "
                    "and set it as an environment variable."
                )

            self._llm = ChatGroq(
                model=GROQ_MODEL,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
                api_key=api_key,
            )
            print(f"[✓] Generator LLM initialized: {GROQ_MODEL}")
        return self._llm

    def _get_rag_context(self, nist_level, principle):
        """
        Retrieve relevant context from the vector store.

        Returns:
            Tuple of (legitimate_context, threat_context) strings
        """
        if self.vector_store is None:
            return (
                "Standard corporate email with professional tone, "
                "proper formatting, and clear structure.",
                f"Phishing email using {principle} influence tactic "
                f"at NIST difficulty level {nist_level}."
            )

        # Get corporate tone examples
        legitimate_docs = self.vector_store.retrieve(
            "legitimate_context",
            f"corporate email professional communication",
            k=2
        )
        legitimate_context = "\n---\n".join(legitimate_docs) if legitimate_docs else \
            "Standard corporate communication with professional tone."

        # Get attack pattern examples matching the principle
        threat_docs = self.vector_store.retrieve(
            "threat_logic",
            f"{principle} influence tactic phishing NIST level {nist_level}",
            k=2
        )
        threat_context = "\n---\n".join(threat_docs) if threat_docs else \
            f"Phishing pattern using {principle} at difficulty level {nist_level}."

        return legitimate_context, threat_context

    def generate(self, nist_level, principle):
        """
        Generate a phishing simulation email.

        Args:
            nist_level: Integer 1-5 (NIST Phish Scale difficulty)
            principle: String, one of CIALDINI_PRINCIPLES

        Returns:
            Dict with email data, or None if generation failed
        """
        # Validate inputs
        if nist_level not in range(1, 6):
            raise ValueError(f"NIST level must be 1-5, got {nist_level}")
        if principle not in CIALDINI_PRINCIPLES:
            raise ValueError(f"Unknown principle: {principle}. Must be one of {CIALDINI_PRINCIPLES}")

        # Get NIST cue mapping
        nist_info = NIST_CUE_MAP[nist_level]

        # Get RAG context
        legitimate_context, threat_context = self._get_rag_context(nist_level, principle)

        # Format the prompt
        user_prompt = GENERATOR_USER_PROMPT.format(
            nist_level=nist_level,
            difficulty_description=nist_info["description"],
            cue_count=nist_info["cue_count"],
            cue_category=nist_info["cue_category"],
            principle=principle,
            legitimate_context=legitimate_context[:1500],  # Truncate to save tokens
            threat_context=threat_context[:1500],
        )

        # Call the LLM
        try:
            from langchain_core.messages import SystemMessage, HumanMessage

            response = self.llm.invoke([
                SystemMessage(content=GENERATOR_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ])

            # Parse JSON response
            raw_text = response.content.strip()
            email_data = self._parse_json_response(raw_text)

            if email_data:
                # Ensure safety: sanitize any accidentally included real links
                email_data = self._sanitize_output(email_data)
                return email_data
            else:
                print("[!] Failed to parse LLM response as JSON")
                return None

        except Exception as e:
            print(f"[!] Generator error: {e}")
            return None

    def _parse_json_response(self, raw_text):
        """
        Extract and parse JSON from LLM response.
        Handles cases where the LLM wraps JSON in markdown code blocks
        or adds extra commentary around the JSON.
        """
        # Try direct JSON parse first
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding JSON object in the text (greedy match for outermost braces)
        brace_match = re.search(r"\{[\s\S]*\}", raw_text)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                # Try fixing common JSON issues: trailing commas, single quotes
                fixed = brace_match.group(0)
                fixed = re.sub(r",\s*}", "}", fixed)  # trailing comma
                fixed = re.sub(r",\s*]", "]", fixed)  # trailing comma in array
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass

        # Last resort: try to extract subject and body from any text
        if len(raw_text) > 50:
            # The LLM wrote something useful but not JSON
            lines = raw_text.strip().split("\n")
            subject_line = lines[0][:100] if lines else "Generated Email"
            return {
                "subject": subject_line.replace("Subject:", "").strip().strip('"'),
                "sender_name": "Training System",
                "sender_email": "training@sim.local",
                "body": raw_text,
                "cues_included": ["raw_llm_output"],
                "intended_nist_level": 0,
                "influence_principle": "Unknown",
                "is_raw_parse": True,
            }

        return None

    def _sanitize_output(self, email_data):
        """
        Safety filter: Replace any real URLs/IPs that slipped through.
        """
        # Regex patterns for real URLs and IPs
        url_pattern = r'https?://[^\s\]\)\"\'<>]+'
        ip_pattern = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'

        body = email_data.get("body", "")

        # Replace real URLs with placeholder
        body = re.sub(url_pattern, "[SAFE_LINK_PLACEHOLDER]", body)
        # Replace real IPs with placeholder
        body = re.sub(ip_pattern, "[SAFE_IP_PLACEHOLDER]", body)

        email_data["body"] = body
        return email_data

    def generate_fallback(self, nist_level, principle):
        """
        Generate a simple fallback email without LLM (for when API fails).
        Uses templates from the synthetic dataset.
        """
        nist_info = NIST_CUE_MAP[nist_level]

        fallback_templates = {
            "Authority": {
                "subject": "Important: Action Required from Management",
                "body": f"Dear Employee,\n\nThis is an urgent message from senior leadership regarding a critical matter. "
                        f"Please review the attached document and respond within 24 hours.\n\n"
                        f"Access document: [SAFE_LINK_PLACEHOLDER]\n\nManagement",
            },
            "Scarcity": {
                "subject": "Last Chance: Offer Expires Today",
                "body": f"You have a limited-time opportunity that expires today. "
                        f"Don't miss out on this exclusive benefit.\n\n"
                        f"Claim now: [SAFE_LINK_PLACEHOLDER]\n\nRewards Team",
            },
            "Social_Proof": {
                "subject": "95% of Your Colleagues Have Already Completed This",
                "body": f"Most of your team has already completed the required action. "
                        f"Don't be the last one.\n\n"
                        f"Complete now: [SAFE_LINK_PLACEHOLDER]\n\nTeam Coordination",
            },
            "Reciprocity": {
                "subject": "A Gift For You - Claim Your Reward",
                "body": f"As a thank you for your hard work, we have a special reward for you. "
                        f"Claim it before it expires.\n\n"
                        f"Claim reward: [SAFE_LINK_PLACEHOLDER]\n\nEmployee Rewards",
            },
            "Commitment": {
                "subject": "Re: Your Pending Action - Step 2 of 3",
                "body": f"You've already started this process. Complete the remaining steps "
                        f"to finalize your submission.\n\n"
                        f"Continue: [SAFE_LINK_PLACEHOLDER]\n\nSystem Notification",
            },
            "Liking": {
                "subject": "A Personal Note from a Colleague",
                "body": f"Hey! I thought you might find this interesting. "
                        f"Check it out when you get a chance.\n\n"
                        f"View: [SAFE_LINK_PLACEHOLDER]\n\nA Friend",
            },
        }

        template = fallback_templates.get(principle, fallback_templates["Authority"])
        return {
            "subject": template["subject"],
            "sender_name": "System Fallback",
            "sender_email": "fallback@training.sim",
            "body": template["body"],
            "cues_included": [f"fallback_template_nist_{nist_level}"],
            "intended_nist_level": nist_level,
            "influence_principle": principle,
            "is_fallback": True,
        }
