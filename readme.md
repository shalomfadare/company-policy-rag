# Company Policy Q&A Assistant

A Retrieval-Augmented Generation (RAG) REST API built with FastAPI that answers employee questions strictly from company policy Markdown documents, returning verified section-level citations or refusing cleanly when the policy documents do not cover a question.

## Project Structure

```text
.
├── main.py              # FastAPI service (/health, POST /ask) and API_CONTRACT.md error handlers
├── retriever.py         # Markdown section chunking, embedding enrichment, and cosine retrieval
├── generator.py         # OpenRouter LLM generation, verbatim quote verification, retry, and refusal fallback
├── evaluate.py          # Evaluation script that runs test_questions.csv and generates results.csv
├── policies/            # Company policy Markdown files (01_... to 09_...)
├── tests/
│   └── test_api.py      # Automated FastAPI TestClient suite
├── test_questions.csv   # 15 evaluation questions
├── results.csv          # Evaluation outputs, citations, outcomes, and notes
├── .env.example         # Environment variable template
└── requirements.txt     # Python dependencies