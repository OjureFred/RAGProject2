# RAG Project 2 — RAG-based QA Agent

This repository contains a small Retrieval-Augmented Generation (RAG) agent that:
- Loads plain text documents from the `data/` folder
- Splits documents into chunks
- Builds a FAISS vector index using sentence-transformers embeddings
- Retrieves relevant chunks for a user query and generates answers via a Hugging Face generation model

## Requirements
- Python 3.9+
- A Hugging Face API token with Inference access

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment
Create a `.env` file in the project root and set your Hugging Face token:

```
HF_TOKEN=your_hf_token_here
```

## Usage
1. Put source `.txt` files under the `data/` folder (examples provided).
2. Run the app:

```bash
python app.py
```

3. Enter questions at the prompt. Type `exit` or `quit` to stop.

## Files
- `app.py`: Main application script (loads data, builds index, queries model).
- `requirements.txt`: Python dependencies.
- `data/`: Example documents (e.g., `fluidmechanics.txt`, `thermodynamics.txt`).

## Configuration & Notes
- The app uses the `sentence-transformers/all-MiniLM-L6-v2` model for embeddings.
- Generation is performed via the Hugging Face `InferenceClient` and the model specified in `GENERATION_MODEL` inside `app.py`.
- Chunking parameters can be adjusted in `split_text_with_metadata` (`chunk_size` and `overlap`).

## Troubleshooting
- If you see `HF_TOKEN environment variable is not set`, ensure `.env` exists and contains `HF_TOKEN`.
- For large document sets, consider using a more efficient FAISS index (e.g., IVF) or persistent index storage.

If you'd like, I can add example `.env` handling, CLI flags, or persistent vector storage next.