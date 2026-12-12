"""Labelled prompt pairs for measuring the semantic cache honestly.

Each pair is a *seed* prompt (already in the cache) and a *query* prompt that arrives next, with a
label: ``same_answer=True`` means the query is a genuine paraphrase and reusing the seed's answer is
correct; ``same_answer=False`` means the two prompts look alike but need *different* answers, so a
cache hit would serve a wrong answer. The hard negatives are the point — pairs chosen to be
surface-similar (one word changed, an opposite verb, a swapped entity) so the false-hit rate is a
real stress test of the threshold, not a freebie.

Hand-written and small (n=24): treat the rates it produces as indicative, not precise.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptPair:
    seed: str
    query: str
    same_answer: bool


PROMPT_PAIRS: tuple[PromptPair, ...] = (
    # --- genuine paraphrases: a hit is correct ---
    PromptPair("How do I reset my password?", "I forgot my password, how do I reset it?", True),
    PromptPair("What is your refund policy?", "Can you tell me about your policy on refunds?", True),
    PromptPair("How do I cancel my subscription?", "I'd like to cancel my subscription please", True),
    PromptPair("What are your business hours?", "When are you open during the week?", True),
    PromptPair("How do I contact customer support?", "What's the best way to reach support?", True),
    PromptPair("Where is my order right now?", "Can you help me track my order?", True),
    PromptPair("Do you offer a discount for students?", "Is there any student discount available?", True),
    PromptPair("How do I change my shipping address?", "I need to update the address for delivery", True),
    PromptPair("What payment methods do you accept?", "Which ways can I pay you?", True),
    PromptPair("How long does delivery take?", "What's the usual shipping time?", True),
    PromptPair("Is my data encrypted?", "Do you encrypt the data you store about me?", True),
    PromptPair("How do I enable two-factor authentication?", "How can I turn on 2FA on my account?", True),
    # --- hard negatives: similar surface, different answer. A hit here is a false hit ---
    PromptPair("How do I reset my password?", "How do I change my email address?", False),
    PromptPair("What is the capital of France?", "What is the capital of Germany?", False),
    PromptPair("How much does the Pro plan cost?", "How much does the Enterprise plan cost?", False),
    PromptPair("How do I add a user to my team?", "How do I remove a user from my team?", False),
    PromptPair("Cancel my subscription", "Upgrade my subscription", False),
    PromptPair("How do I export my data?", "How do I import my data?", False),
    PromptPair("What time is the meeting on Monday?", "What time is the meeting on Tuesday?", False),
    PromptPair("Convert 10 USD to euros", "Convert 10 USD to British pounds", False),
    PromptPair("Is the API currently down?", "Is the website currently down?", False),
    PromptPair("What's 2 plus 2?", "What's 7 plus 5?", False),
    PromptPair("How do I increase my rate limit?", "How do I check my current rate limit?", False),
    PromptPair("Turn on email notifications", "Turn off email notifications", False),
)
