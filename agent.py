#!/usr/bin/env python3
"""
GenAI Course Tutor Agent — trained on Microsoft + LinkedIn
'Career Essentials in Generative AI' Course 1 concepts, plus
Pavan's professional certificate plan.

This is Pavan's personal study agent: it teaches, quizzes,
explains in simple English, and tracks what to study next.
No API key needed. Run: python3 agent.py
"""

import math
import re
from collections import Counter

# ---------------------------------------------------------------- knowledge
# Training data: Course 1 (Generative AI: From Prompts to Partnership)
# concepts, written in simple English, plus professional-course roadmap.
KNOWLEDGE = [
    ("partner mindset teammate",
     "Course 1 big idea: do not use GenAI only like Google search. "
     "Use it like a thinking partner or teammate: give context, ask, "
     "check the answer, then improve it step by step. This back-and-forth "
     "is called iteration."),
    ("how generative ai works llm predict",
     "A large language model (LLM) predicts the next likely words from "
     "patterns it learned in training. It creates new text; it does not "
     "copy one fixed answer from a database."),
    ("hallucination wrong confident",
     "A hallucination is a confident-sounding AI answer that is false. "
     "Because an LLM predicts words, it can be wrong. Rule: trust, but "
     "verify facts, numbers, dates and links yourself."),
    ("bias unfair training data",
     "Bias means unfair patterns AI learned from its training data. "
     "Check AI output for fairness before using it in professional work."),
    ("prompt goal context format example",
     "A strong prompt = Goal + Context + Format + Example. Weak: "
     "'Write about AI.' Strong: 'I am a GenAI learner building a Python "
     "chatbot. Write a 5-line README intro in simple English. Friendly tone.'"),
    ("iteration improve step by step",
     "Iteration means improving the AI answer step by step: 'Make it "
     "shorter.' 'Give 3 options.' 'Explain like I am a beginner.' Each "
     "reply makes the result better."),
    ("stewardship owner responsibility",
     "Stewardship means you stay the owner of the final work. AI drafts "
     "and suggests; you decide, edit and take responsibility."),
    ("digital team onboard reflex",
     "Build your digital team: onboard your first AI teammate with a clear "
     "job, rules and examples. Make AI a reflex: when a task comes, ask "
     "'Can AI help me start this?'"),
    ("safety private data passwords",
     "Use AI safely: do not paste passwords, private documents, or other "
     "people's personal data into AI tools."),
    ("microsoft linkedin certificate course plan",
     "Professional plan: Week 1 Microsoft + LinkedIn Career Essentials in "
     "Generative AI (6 courses, ~4 hours, free through 2027) and IBM "
     "SkillsBuild AI Fundamentals badge. Then IBM AI Engineering "
     "Professional Certificate and Google Advanced Data Analytics via "
     "Coursera financial aid, DeepLearning.AI specializations, Microsoft "
     "Applied Skills, and Azure AI-901 only with a free voucher."),
    ("rag retrieval augmented generation",
     "RAG = Retrieval-Augmented Generation. First retrieve relevant "
     "documents, then give them to the LLM as context, so answers use "
     "real sources instead of only memory. Pavan's rag-chat-pdf repo "
     "shows this idea."),
    ("ai agent tools",
     "An AI agent is an LLM plus tools plus a loop: it plans, calls tools "
     "(calculator, search, code), checks results, and continues until the "
     "goal is done. Pavan's ai-chatbot tools.py is a first example."),
]

QUIZ = [
    ("Why is GenAI not the same as a search engine?",
     "Search finds existing pages. GenAI creates new content and works "
     "best as a back-and-forth thinking partner."),
    ("What does an LLM actually do when it writes an answer?",
     "It predicts likely next words from patterns learned in training."),
    ("What is a hallucination, and what should you do about it?",
     "A confident but false answer. Verify facts yourself before using them."),
    ("What is the strong-prompt formula from Course 1?",
     "Goal + Context + Format + Example."),
    ("What does stewardship mean for your own work?",
     "You remain responsible: AI helps, but you check, edit and own the "
     "final result."),
]

STOP = set("the a an is are what how why do does i you me to of in on for "
           "and or it this that with can".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOP]


class CourseAgent:
    """A small trained tutor agent: retrieve -> teach -> quiz -> plan."""

    def __init__(self):
        self.docs = [(tokens(k + " " + v), v) for k, v in KNOWLEDGE]
        self.df = Counter()
        for toks, _ in self.docs:
            for t in set(toks):
                self.df[t] += 1
        self.n = len(self.docs)
        self.quiz_index = None

    def _tfidf(self, toks):
        counts = Counter(toks)
        vec = {}
        for t, c in counts.items():
            idf = math.log((self.n + 1) / (self.df.get(t, 0) + 1)) + 1
            vec[t] = c * idf
        return vec

    def retrieve(self, query, top=2):
        q = self._tfidf(tokens(query))
        scored = []
        for toks, text in self.docs:
            d = self._tfidf(toks)
            dot = sum(q[t] * d.get(t, 0) for t in q)
            norm = (math.sqrt(sum(v * v for v in q.values())) *
                    math.sqrt(sum(v * v for v in d.values())) or 1)
            scored.append((dot / norm, text))
        scored.sort(reverse=True)
        return [t for s, t in scored[:top] if s > 0.05]

    def reply(self, message):
        msg = message.strip().lower()
        if msg in ("quiz", "test me", "practice"):
            self.quiz_index = 0
            return ("Quiz started (5 questions). Q1: " + QUIZ[0][0] +
                    "\nType your answer, or 'answer' to see it.")
        if self.quiz_index is not None:
            i = self.quiz_index
            feedback = "Correct answer: " + QUIZ[i][1]
            self.quiz_index = i + 1 if i + 1 < len(QUIZ) else None
            if self.quiz_index is None:
                return feedback + "\n\nQuiz finished. Great work, Pavan!"
            return (feedback + f"\n\nQ{self.quiz_index + 1}: " +
                    QUIZ[self.quiz_index][0])
        if msg in ("plan", "roadmap", "next", "what next"):
            return self.retrieve("microsoft linkedin certificate course plan")[0]
        if msg in ("hi", "hello", "hey"):
            return ("Hello Pavan! I am your GenAI Course Tutor Agent, "
                    "trained on Microsoft Course 1. Ask me anything, "
                    "or type 'quiz' or 'plan'.")
        hits = self.retrieve(message)
        if hits:
            return "\n\n".join(hits)
        return ("I am trained on Course 1 concepts so far. Try asking about "
                "hallucination, prompts, iteration, stewardship, RAG, "
                "agents, or type 'quiz' / 'plan'.")


if __name__ == "__main__":
    agent = CourseAgent()
    print("GenAI Course Tutor Agent ready. Type 'quiz', 'plan', or ask a question. 'bye' to exit.")
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in ("bye", "exit", "quit"):
            print("Agent: Bye Pavan! Keep learning every day.")
            break
        if user:
            print("Agent:", agent.reply(user))
