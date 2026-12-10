### Full `README.md`

```markdown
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

```

## Setup Steps

1. **Clone the repository and enter the project folder:**
```bash
git clone <your-repo-url>
cd ComanyPolicyRAG

```


2. **Create and activate a virtual environment:**
```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

```


3. **Install dependencies:**
```bash
pip install -r requirements.txt

```


4. **Configure environment variables:**
Copy `.env.example` to `.env` and set your OpenRouter API key:
```bash
cp .env.example .env

```


Edit `.env`:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
PORT=8000
POLICIES_DIR=policies
TOP_K=5

```



## Running the Service

Start the API server (listens on port `8000` by default, configurable via `PORT`):

```bash
python main.py

```

Check service health:

```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
# {"status":"ok"}

```

Ask a policy question (`question` must be `1–1000` characters):

```bash
curl -X POST [http://127.0.0.1:8000/ask](http://127.0.0.1:8000/ask) \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'

```

Error responses return `{"error": "<short message>"}` with `400`/`422` for invalid or empty input and `500` on internal failures.

## Running Evaluation & Tests

* **Generate `results.csv` from `test_questions.csv**` (with the server running):
```bash
python evaluate.py

```


* **Run automated endpoint and contract tests:**
```bash
pytest -v

```



## Models Used

* **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense embeddings, L2-normalized for fast dot-product cosine similarity).
* **Generator LLM:** `meta/muse-ember-1.1:free` via the OpenRouter Chat Completions API.

## Design Choices & Rationale

1. **Document Splitting (`retriever.py`):**
Policy files in `policies/` are split by Markdown section headings into `Chunk` objects (`doc_id`, `overview`, `section`, `text`). Splitting along section boundaries keeps related rules together and maps directly to `doc_id#section` citations.
2. **Embedding Model & Metadata Enrichment (`retriever.py`):**
`all-MiniLM-L6-v2` encodes all 58 policy chunks once at startup (`lifespan`) into a `(58, 384)` L2-normalized NumPy matrix. Each chunk's `overview` and `section` header are prepended to the text passed into the encoder so cross-policy queries (such as linking a domestic hotel stay to expense approval thresholds) retrieve the relevant policy sections while keeping `chunk.text` unmodified for quote verification.
3. **Number of Retrieved Chunks (`TOP_K = 5`):**
`retrieve_top_k` retrieves the top `5` chunks by cosine similarity by default, giving the generator enough multi-section and multi-document context while keeping latency well under the 60-second limit.
4. **Grounded Citations & Refusal Mechanism (`generator.py`):**
The generator produces structured JSON (`answered`, `answer`, `citations`). Every cited quote is normalized (`_normalize_text`, ignoring Markdown markers like `**`, `#`, `-` and extra whitespace) and verified verbatim against the corresponding chunk (`verify_citations`). Unverified citations or missing evidence trigger a targeted retry and fall back to a refusal (`answered: false`, `citations: []`) stating that the policy documents do not cover the question rather than guessing.

## Evaluation Summary (`test_questions.csv` -> `results.csv`)

| Metric | Count |
| --- | --- |
| **Total Test Questions** | **15** |
| **Correct Answers** | **12** |
| **Correct Refusals** | **3** |
| **Failures** | **0** |


## Link to folder containing the optional deliverables
https://drive.google.com/drive/folders/1QqPVb96D00-GDUldD4GDcOaWMrfaMqjK?usp=sharing