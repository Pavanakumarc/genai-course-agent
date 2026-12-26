# GenAI Course Tutor Agent 🤖

Pavan's personal study agent, **trained on Microsoft + LinkedIn
"Career Essentials in Generative AI" — Course 1: Generative AI,
From Prompts to Partnership**, plus his professional certificate plan.

## What this agent does
- **Teaches** Course 1 concepts in simple English (partner mindset,
  how LLMs work, hallucination, bias, strong prompts, iteration,
  stewardship, digital team, AI safety)
- **Quizzes** you with 5 practice questions and correct answers
- **Plans** your professional certificate roadmap
- Also knows RAG and AI agents from Pavan's other projects

## How it is "trained"
The agent's knowledge base in `agent.py` is the training data:
each entry is a concept + simple-English explanation. Retrieval uses
TF-IDF (the same RAG-style idea as the ai-chatbot and rag-chat-pdf
repos): your question is matched to the closest trained concepts.

As Pavan finishes each course, new concepts are added to the
knowledge base — the agent grows with him. Daily upgrades are
managed by Kai.

## Run it
```bash
python3 agent.py
```
Try:
- `What is a hallucination?`
- `How to write a strong prompt?`
- `quiz`
- `plan`

No API key needed. Pure Python.

## Roadmap
- [x] Course 1 concepts + quiz + plan
- [ ] Course 2: Everyday AI Concepts
- [ ] IBM AI Fundamentals concepts
- [ ] Web UI
- [ ] Real LLM (Gemini / Ollama) with this knowledge as context

Built by Pavan Kumar while learning Generative AI.
GitHub: https://github.com/Pavanakumarc
