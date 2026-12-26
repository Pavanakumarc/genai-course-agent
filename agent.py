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
    ("narrow ai broad ai self driving gps",
     "Narrow AI does one specific task. Broad AI combines many Narrow AI "
     "systems. Example: a self-driving car Broad AI combines GPS location, "
     "computer vision, braking and steering narrow systems."),
    ("augmented intelligence human control",
     "Augmented intelligence means AI helps humans and humans stay in "
     "control and make final decisions. IBM focuses on augmenting human "
     "intelligence, not replacing it."),
    ("ai predict patterns",
     "One word for what AI does: predict. AI learns patterns from data and "
     "predicts outcomes: classification, regression and recommendations."),
    ("three eras computing tabulation programming ai",
     "IBM three eras: Tabulation sorted data into structures for insight; "
     "Programming followed coded instructions and handled multiple tasks; "
     "Era of AI learns patterns, predicts, and scales across industries. "
     "Deep Blue chess, self-driving desert robot and Watson Jeopardy are "
     "AI-era milestones."),
    ("structured semi-structured unstructured data",
     "Structured data fits rows and columns, like spreadsheets and flight "
     "schedules. Semi-structured data uses tags or metadata, like JSON or "
     "email headers. Unstructured data has no fixed structure: text, "
     "images, audio, video and social posts. About 80% of world data is "
     "unstructured."),
    ("machine learning dark data probabilistic",
     "Machine learning analyzes unstructured and dark data quickly by "
     "searching many factor combinations. It gives probabilistic answers "
     "with confidence levels, not only binary yes/no decisions, so humans "
     "can decide in complex cases like medical treatment."),
    ("supervised unsupervised reinforcement learning",
     "Supervised learning uses labeled data for classification and "
     "regression. Unsupervised learning finds patterns in unlabeled data, "
     "like clustering and recommendations. Reinforcement learning learns "
     "by trial and error with rewards, like AlphaGo."),
    ("narrow broad general ai levels",
     "Narrow AI does one task, like Netflix recommendations. Broad AI "
     "combines related Narrow systems across a business process. General "
     "AI would perform any intellectual task a human can; it is a future "
     "level, not today's normal AI."),
    ("ai everywhere instrumented planet",
     "AI everywhere means AI entering all industries, improving "
     "productivity and creating opportunities. An instrumented planet "
     "uses billions of sensors to improve safety, sustainability and "
     "security."),
    ("nlp natural language processing corpus tokens",
     "NLP helps computers understand and manipulate spoken and written "
     "human language. A corpus is the text collection used for learning. "
     "Preprocessing includes sentence segmentation, tokenization into "
     "tokens, stemming, lemmatization, part-of-speech tagging and named "
     "entity recognition."),
    ("project debater rebuttal cognitive ai",
     "IBM Project Debater showed NLP arguing from a corpus. In debate, "
     "listening and rebuttal matter: understand the opponent, respond to "
     "their points, then summarize and close. Cognitive AI functions are "
     "understand, reason, learn and interact."),
    ("sentiment emotion classification nlp",
     "Sentiment analysis classifies text as positive, negative or neutral "
     "and measures strength. Emotion detection identifies feelings like "
     "anger or joy and can escalate a frustrated customer to a human. "
     "Classification sorts items into categories by learning from examples."),
    ("chatbot intent entity dialog frontend backend",
     "A chatbot frontend is the messaging channel users see. Backend NLU "
     "finds intent, meaning the user's purpose, and entities, key noun "
     "details. Dialog management controls conversation flow; generation "
     "creates the reply. Chatbots work best for FAQs and limited domains."),
    ("computer vision cnn gan facial recognition",
     "Computer vision lets AI interpret images. A CNN identifies patterns "
     "and features in small image parts for classification, X-ray analysis, "
     "stop-sign detection and facial recognition. A GAN uses a generator "
     "against a discriminator to create realistic images."),
    ("classical machine learning decision tree linear logistic regression",
     "Classical ML: decision trees use yes/no splits; linear regression "
     "predicts continuous numbers like house price or salary; logistic "
     "regression uses sigmoid 0 to 1 for binary likelihood like purchase "
     "or pass. Classical ML is faster, needs less data, easier interpret."),
    ("neural network perceptron hidden layer weights deep learning",
     "Neural networks inspired by human brain neurons. Perceptron flow: "
     "input layer to hidden layers where activation algorithms fire, then "
     "output layer. Weights show importance. Deep learning uses many "
     "hidden layers, excels large unstructured images/text, needs big "
     "data and compute."),
    ("generative ai vae gan autoregressive limitations",
     "Generative AI creates new original content from prompt/data: text, "
     "image, music, code. Model types include VAEs, GANs and "
     "autoregressive models. IBM limitations listed: lack of originality "
     "and bias in generated content; also verify accuracy in practice."),
    ("future ai quantum personalization instrumented planet general",
     "Future AI trends: quantum computing, personalization, AI everywhere "
     "across industries, instrumented planet sensors improving Earth "
     "safety sustainability security, and General AI likely 2050 beyond."),
    ("watson studio autoai project asset catalog storage",
     "IBM Watson Studio IDE is integrated development environment. Workflow: "
     "provision database Cloud Object Storage first, create project, add CSV "
     "as asset, preview training data, use Catalog AI/ML, associate Machine "
     "Learning service, AutoAI experiment. Dashboard displays results; "
     "collaborative environment helps teams."),
    ("confusion matrix holdout binary classification notebook",
     "Binary classification predicts two options risk/no risk. Holdout data "
     "is testing data. Confusion matrix labels depend positive class; in IBM "
     "loan example No Risk predicted+observed was true positive. Save model "
     "continue additional data; save Jupyter notebook edit code/algorithms "
     "and use different dataset. Notebook first view-only, editable saved "
     "notebook not trusted until trust."),
    ("ai ethics fairness robustness explainability transparency privacy pillars",
     "IBM AI ethics five pillars fairness robustness explainability "
     "transparency privacy. AI ethics multidisciplinary field optimize "
     "beneficial impact reduce adverse. Fairness minimize unwanted bias, "
     "systematic error unfair outcomes, privileged favorable unprivileged "
     "less favorable. Protected attributes race age sex ethnicity."),
    ("adversarial robustness poisoning evasion attack training",
     "Robust AI withstands intentional unintentional interference, handles "
     "malicious attacks without unintentional harm, accurate despite bogus "
     "data. Adversarial examples poisoning and evasion. Poisoning training "
     "phase: update features labels, modify architecture parameters logic, "
     "inject malicious training samples."),
    ("explainability interpretability transparency governance roles",
     "Explainability anyone describe prediction recommendation, everyday "
     "people understand how why. Interpretability degree observer understands "
     "cause decision, clear flow. Explanations change by persona; doctors "
     "need both. Transparency disclosing data design model evaluation "
     "deployment, trustworthy transparent, share who access what collected. "
     "Data roles Model Lead Data Scientist Data Engineer; design Model Lead "
     "Business Owner; deployment AI Ops; algorithms Model team."),
    ("privacy personal sensitive information membership inference controls",
     "Personal information name postal employer home address; favorite color "
     "not PI. Sensitive SPI protest arrest. Membership inference determines "
     "person in training set. Data minimization collect only needed, no "
     "mailing address. Differential privacy random noise training reduce "
     "individual impact. Before deploy IBM controls differential privacy "
     "model anonymization."),
    ("ai jobs roles business intelligence nlp engineer skills industries",
     "AI job landscape most industries hiring AI professionals. Business "
     "intelligence developer analyzes complex data business market trends "
     "increase profitability. NLP engineer human language voice assistants "
     "speech recognition. Workplace skills communication teamwork; advanced "
     "technical Python TensorFlow machine learning."),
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
