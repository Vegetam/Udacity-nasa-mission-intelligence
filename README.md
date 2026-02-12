# 🚀 NASA Mission Intelligence (RAG)

A retrieval-augmented Q&A system over NASA mission documents:
**Apollo 11**, **Apollo 13**, and **Challenger / STS-51L**.

Answers are grounded in retrieved NASA text chunks stored in **ChromaDB**.

---

## What’s inside

- `embedding_pipeline.py` — chunks raw text files, creates OpenAI embeddings, and persists them to ChromaDB.
- `rag_client.py` — semantic retrieval from ChromaDB + clean context construction (with snippet/source labels).
- `llm_client.py` — OpenAI chat client with a NASA-expert system prompt and conversation history.
- `ragas_evaluator.py` — evaluation using RAGAS (Faithfulness + Answer Relevancy, optional ROUGE).
- `chat.py` — Streamlit app that ties everything together.
- `evaluation_dataset.txt` — sample questions for batch evaluation.

---

## Data layout (already included)

This project includes a `data/` folder with mission subfolders:

- `data/apollo11/`
- `data/apollo13/`
- `data/challenger/`

✅ **Mission labeling is inferred from the folder name**, not the filename.  
Keep mission documents inside these folders.

Supported file types: `.txt` and `.md`

---

## Setup

### 1) Install dependencies

```bash
python -m pip install -r requirements.txt
```

2) Set your API key

```bash
export OPENAI_API_KEY="..."
```

3) Add documents

Put your mission transcripts / technical docs in `./data` as `.txt` or `.md` files.

**Mission labeling** is inferred from filename (e.g. `apollo_13_*.txt`, `apollo11.txt`, `challenger.txt`).

## Build the vector database

```bash
python embedding_pipeline.py ^
  --docs-dir data ^
  --chroma-dir chromadb ^
  --collection-name nasa_missions ^
  --chunk-size 1200 ^
  --chunk-overlap 200 ^
  --update-mode replace
```

Inspect stats:

```bash
python embedding_pipeline.py --chroma-dir chromadb --collection-name nasa_missions --stats-only
```

## Run the chat app

```bash
streamlit run chat.py
```

## Batch evaluation

`evaluation_dataset.txt` contains sample questions and short expected answers.

```bash
python ragas_evaluator.py --dataset evaluation_dataset.txt --chroma-dir chromadb --collection-name nasa_missions --mission All --top-k 6 --answer-model gpt-5.1-chat-latest --eval-llm-model gpt-4o-mini
```

## Notes on update modes

- `skip`: if a chunk ID already exists, it’s skipped.
- `update`: chunk IDs include a content hash, so edits to source text will produce new IDs; we upsert to keep the latest.
- `replace`: deletes all chunks for a source file before indexing it.

## Project structure

```
.
├── chat.py
├── embedding_pipeline.py
├── llm_client.py
├── rag_client.py
├── ragas_evaluator.py
├── utils.py
├── evaluation_dataset.txt
├── data/
├── chromadb/
└── requirements.txt
```
