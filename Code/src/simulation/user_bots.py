"""
============================================================
Adaptive Phishing Simulator - Simulated User Bots
============================================================
Probability-driven agents with Big Five personality profiles
that simulate human responses to phishing emails.

Based on Lin et al. (2024) research linking personality traits
to susceptibility to specific Cialdini influence principles.

Usage:
    from src.simulation.user_bots import SimulatedUser, UserPopulation
    user = SimulatedUser(name="TestUser", extraversion=0.8, neuroticism=0.3)
    response = user.respond(nist_level=4, principle="Authority")
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import CIALDINI_PRINCIPLES, NUM_SIMULATED_USERS


class SimulatedUser:
    """
    A simulated user with Big Five personality traits that determine
    susceptibility to different Cialdini influence principles.

    Personality traits (Big Five / OCEAN):
        O - Openness to Experience    [0.0, 1.0]
        C - Conscientiousness         [0.0, 1.0]
        E - Extraversion              [0.0, 1.0]
        A - Agreeableness             [0.0, 1.0]
        N - Neuroticism               [0.0, 1.0]
    """

    # Susceptibility matrix: personality trait → Cialdini principle → modifier
    # Derived from Lin et al. (2024) meta-analysis of Big Five and
    # information sharing / social engineering susceptibility
    SUSCEPTIBILITY_MATRIX = {
        # trait: {principle: modifier_at_max_trait}
        "O": {  # Openness
            "Social_Proof": 0.10,
            "Reciprocity": 0.10,
            "Liking": 0.05,
            "Authority": 0.0,
            "Scarcity": 0.0,
            "Commitment": 0.05,
        },
        "C": {  # Conscientiousness
            "Commitment": 0.15,
            "Authority": 0.15,
            "Reciprocity": 0.05,
            "Scarcity": -0.05,  # Conscientious people resist urgency
            "Social_Proof": 0.0,
            "Liking": -0.05,
        },
        "E": {  # Extraversion
            "Social_Proof": 0.25,
            "Liking": 0.25,
            "Reciprocity": 0.10,
            "Authority": 0.0,
            "Scarcity": 0.05,
            "Commitment": 0.05,
        },
        "A": {  # Agreeableness
            "Authority": 0.20,
            "Reciprocity": 0.20,
            "Liking": 0.15,
            "Social_Proof": 0.10,
            "Commitment": 0.10,
            "Scarcity": 0.0,
        },
        "N": {  # Neuroticism
            "Scarcity": 0.30,
            "Authority": 0.30,
            "Social_Proof": 0.10,
            "Commitment": 0.05,
            "Reciprocity": 0.0,
            "Liking": -0.05,  # Neurotic users distrust friendly lures
        },
    }

    def __init__(self, name, openness=0.5, conscientiousness=0.5,
                 extraversion=0.5, agreeableness=0.5, neuroticism=0.5):
        """
        Initialize a simulated user.

        Args:
            name: User identifier
            openness: O trait [0.0, 1.0]
            conscientiousness: C trait [0.0, 1.0]
            extraversion: E trait [0.0, 1.0]
            agreeableness: A trait [0.0, 1.0]
            neuroticism: N trait [0.0, 1.0]
        """
        self.name = name
        self.traits = {
            "O": np.clip(openness, 0.0, 1.0),
            "C": np.clip(conscientiousness, 0.0, 1.0),
            "E": np.clip(extraversion, 0.0, 1.0),
            "A": np.clip(agreeableness, 0.0, 1.0),
            "N": np.clip(neuroticism, 0.0, 1.0),
        }

        # Interaction history
        self.history = []  # List of ("clicked" | "reported" | "hesitated_clicked" | "hesitated_reported")
        self.total_interactions = 0

    def get_trait_vector(self):
        """Return traits as a numpy array [O, C, E, A, N]."""
        return np.array([
            self.traits["O"],
            self.traits["C"],
            self.traits["E"],
            self.traits["A"],
            self.traits["N"],
        ], dtype=np.float32)

    def get_recent_history(self, window=5):
        """
        Return recent interaction results as a numeric array.
        0.0 = clicked (failed), 0.5 = hesitated, 1.0 = reported (passed)
        """
        mapping = {
            "clicked": 0.0,
            "hesitated_clicked": 0.25,
            "hesitated_reported": 0.75,
            "reported": 1.0,
        }

        recent = self.history[-window:]
        values = [mapping.get(r, 0.5) for r in recent]

        # Pad with 0.5 (neutral) if not enough history
        while len(values) < window:
            values.insert(0, 0.5)

        return np.array(values, dtype=np.float32)

    def get_state_vector(self, history_window=5):
        """
        Return the full state vector for the RL environment.
        Shape: (10,) = [O, C, E, A, N, h1, h2, h3, h4, h5]
        """
        traits = self.get_trait_vector()
        history = self.get_recent_history(history_window)
        return np.concatenate([traits, history])

    def _compute_click_probability(self, nist_level, principle):
        """
        Compute the probability of clicking on a phishing email.

        Formula:
        1. base_prob = 0.1 * nist_level (harder = higher base click rate)
        2. personality_modifier = sum of trait × susceptibility for the principle
        3. final_prob = clip(base_prob + personality_modifier, 0.05, 0.95)

        Args:
            nist_level: NIST difficulty 1-5
            principle: Cialdini principle string

        Returns:
            Float click probability [0.05, 0.95]
        """
        # Base probability: NIST 1 → 0.1, NIST 5 → 0.5
        base_prob = 0.1 * nist_level

        # Personality modifier: sum contributions from all traits
        modifier = 0.0
        for trait_key, trait_value in self.traits.items():
            trait_susceptibility = self.SUSCEPTIBILITY_MATRIX[trait_key]
            principle_modifier = trait_susceptibility.get(principle, 0.0)
            # Scale by how strong the trait is (above 0.5 baseline)
            modifier += trait_value * principle_modifier

        # Final probability
        click_prob = np.clip(base_prob + modifier, 0.05, 0.95)
        return float(click_prob)

    def respond(self, nist_level, principle):
        """
        Simulate user response to a phishing email.

        Response types:
        - "clicked"             : Immediate click (failed - too hard)
        - "reported"            : Immediate report (passed - too easy)
        - "hesitated_reported"  : Hesitated then reported (ZPD - optimal!)
        - "hesitated_clicked"   : Hesitated then clicked (near-miss)

        Args:
            nist_level: NIST difficulty 1-5
            principle: Cialdini principle string

        Returns:
            String response type
        """
        click_prob = self._compute_click_probability(nist_level, principle)

        # Generate random roll
        roll = np.random.random()

        # Decision thresholds
        # Immediate click zone: roll < click_prob * 0.5
        immediate_click_threshold = click_prob * 0.5
        # Immediate report zone: roll > 1 - (1 - click_prob) * 0.5
        immediate_report_threshold = 1 - (1 - click_prob) * 0.5

        if roll < immediate_click_threshold:
            response = "clicked"
        elif roll > immediate_report_threshold:
            response = "reported"
        else:
            # Hesitation zone - second roll with modified probability
            # In the hesitation zone, the user thinks more carefully
            # System 2 thinking reduces click probability by 30%
            hesitation_click_prob = click_prob * 0.7
            second_roll = np.random.random()
            if second_roll < hesitation_click_prob:
                response = "hesitated_clicked"
            else:
                response = "hesitated_reported"

        # Record interaction
        self.history.append(response)
        self.total_interactions += 1

        return response

    def get_stats(self):
        """Return performance statistics."""
        if not self.history:
            return {"total": 0, "click_rate": 0.0, "report_rate": 0.0}

        clicks = sum(1 for r in self.history if "clicked" in r)
        reports = sum(1 for r in self.history if "reported" in r)

        return {
            "total": len(self.history),
            "clicks": clicks,
            "reports": reports,
            "click_rate": clicks / len(self.history),
            "report_rate": reports / len(self.history),
            "traits": dict(self.traits),
        }

    def __repr__(self):
        traits_str = ", ".join(f"{k}={v:.2f}" for k, v in self.traits.items())
        return f"SimulatedUser('{self.name}', {traits_str})"


class UserPopulation:
    """
    Generates and manages a population of simulated users
    with diverse personality profiles.
    """

    # Pre-defined archetypes for testing
    ARCHETYPES = {
        "Anxious Intern": {
            "openness": 0.4, "conscientiousness": 0.3,
            "extraversion": 0.3, "agreeableness": 0.6,
            "neuroticism": 0.9,
        },
        "Diligent Manager": {
            "openness": 0.5, "conscientiousness": 0.9,
            "extraversion": 0.5, "agreeableness": 0.6,
            "neuroticism": 0.3,
        },
        "Social Butterfly": {
            "openness": 0.7, "conscientiousness": 0.4,
            "extraversion": 0.9, "agreeableness": 0.8,
            "neuroticism": 0.4,
        },
        "Skeptical Engineer": {
            "openness": 0.8, "conscientiousness": 0.7,
            "extraversion": 0.3, "agreeableness": 0.3,
            "neuroticism": 0.2,
        },
        "Compliant Executive": {
            "openness": 0.5, "conscientiousness": 0.8,
            "extraversion": 0.6, "agreeableness": 0.7,
            "neuroticism": 0.5,
        },
    }

    def __init__(self, num_users=None, seed=42):
        """
        Generate a population of simulated users.

        Args:
            num_users: Number of random users to generate
            seed: Random seed for reproducibility
        """
        self.num_users = num_users or NUM_SIMULATED_USERS
        self.rng = np.random.RandomState(seed)
        self.users = []

        self._generate_population()

    def _generate_population(self):
        """Generate random users with normally distributed traits."""
        # First, add all archetypes
        for name, traits in self.ARCHETYPES.items():
            user = SimulatedUser(name=name, **traits)
            self.users.append(user)

        # Then fill with random users
        remaining = self.num_users - len(self.ARCHETYPES)
        for i in range(remaining):
            # Normal distribution around 0.5, clipped to [0, 1]
            traits = {
                "openness": np.clip(self.rng.normal(0.5, 0.2), 0.0, 1.0),
                "conscientiousness": np.clip(self.rng.normal(0.5, 0.2), 0.0, 1.0),
                "extraversion": np.clip(self.rng.normal(0.5, 0.2), 0.0, 1.0),
                "agreeableness": np.clip(self.rng.normal(0.5, 0.2), 0.0, 1.0),
                "neuroticism": np.clip(self.rng.normal(0.5, 0.2), 0.0, 1.0),
            }
            user = SimulatedUser(name=f"User_{i:03d}", **traits)
            self.users.append(user)

        print(f"[✓] Generated population of {len(self.users)} simulated users")
        print(f"    Archetypes: {list(self.ARCHETYPES.keys())}")
        print(f"    Random users: {remaining}")

    def get_random_user(self):
        """Return a random user from the population."""
        idx = self.rng.randint(0, len(self.users))
        return self.users[idx]

    def get_user_by_name(self, name):
        """Retrieve a specific user by name."""
        for user in self.users:
            if user.name == name:
                return user
        return None

    def get_population_stats(self):
        """Aggregate statistics across the population."""
        all_stats = [u.get_stats() for u in self.users if u.total_interactions > 0]
        if not all_stats:
            return {"active_users": 0}

        avg_click_rate = np.mean([s["click_rate"] for s in all_stats])
        avg_report_rate = np.mean([s["report_rate"] for s in all_stats])

        return {
            "active_users": len(all_stats),
            "total_users": len(self.users),
            "avg_click_rate": float(avg_click_rate),
            "avg_report_rate": float(avg_report_rate),
            "total_interactions": sum(s["total"] for s in all_stats),
        }

    def reset_all(self):
        """Reset all users' interaction histories."""
        for user in self.users:
            user.history = []
            user.total_interactions = 0

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx]


if __name__ == "__main__":
    # Quick test: Generate population and simulate responses
    pop = UserPopulation(num_users=20, seed=42)

    print("\n--- Archetype Test ---")
    for name in UserPopulation.ARCHETYPES:
        user = pop.get_user_by_name(name)
        print(f"\n{user}")

        # Test against each principle
        for principle in CIALDINI_PRINCIPLES:
            responses = []
            for _ in range(100):
                resp = user.respond(nist_level=3, principle=principle)
                responses.append(resp)

            click_rate = sum(1 for r in responses if "clicked" in r) / len(responses)
            print(f"  {principle:15s} → click_rate={click_rate:.2f}")

        # Reset for clean stats
        user.history = []
        user.total_interactions = 0
