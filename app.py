"""RAG Project 2

Simple Retrieval-Augmented Generation (RAG) example.

This module loads plain-text documents from the `data/` folder, splits them
into fixed-size chunks with overlap, computes embeddings with
`sentence-transformers`, indexes them with FAISS, and answers user queries by
retrieving relevant chunks and streaming responses from a Hugging Face
generation model via `InferenceClient`.

Usage:
    1. Create a `.env` file containing `HF_TOKEN` (Hugging Face token).
    2. Put source `.txt` files in the `data/` folder.
    3. Run `python app.py` and ask questions at the prompt.

Adjust `chunk_size`, `overlap`, or the generation model constant as needed.
"""

import os
from click import prompt
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient

load_dotenv()

HF_Token = os.getenv("HF_TOKEN")

if not HF_Token:
    raise ValueError("HF_TOKEN environment variable is not set. Please set it in your .env file.")

client = InferenceClient(token=HF_Token)

GENERATION_MODEL = "deepseek-ai/DeepSeek-V4-Pro"

embedding_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def load_all_files(folder_path: str) -> dict[str, str]:
    """
    Loads all text files from a folder.

    Args:
        folder_path (str): The path to the folder containing text files.

    Returns:
        dict[str, str]: A dictionary with file names as keys and file contents as values.
    """
    files_content = {}
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.txt'):
            file_path = os.path.join(folder_path, file_name)
            with open(file_path, 'r', encoding='utf-8') as file:
                files_content[file_name] = file.read()
    return files_content

def split_text_with_metadata(files_content: dict[str, str], chunk_size: int = 80, overlap: int = 20) -> tuple[list[str], list[dict]]:
    """
    Splits text from multiple files into chunks with metadata.

    Args:
        files_content (dict[str, str]): Dictionary with file names and their contents.
        chunk_size (int): The size of each chunk.
        overlap (int): The number of overlapping characters between chunks.

    Returns:
        tuple[List[str], List[Dict]]: A tuple containing list of text chunks and list of metadata dicts.
    """
    chunks = []
    metadata = []

    for file_name, text in files_content.items():
        words = text.split()
        
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk = words[start:end]

            if chunk:
                chunks.append(" ".join(chunk))
                metadata.append({"source_file": file_name, "chunk_index": len(chunks) - 1})

            start += chunk_size - overlap
        
    return chunks, metadata

def create_vector_store(chunks: list[str]):
    """
    Creates a FAISS vector store from the provided text chunks.

    Args:
        chunks (List[str]): A list of text chunks.
    
    """
    # Generate embeddings for each chunk
    embeddings = embedding_model.encode(chunks, normalize_embeddings=True)

    embeddings = np.array(embeddings).astype('float32')

    # Create a FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index

def retrieve_relevant_chunks_with_metadata(query: str, index, chunks: list[str], metadata: list[dict], top_k: int = 3):
    """
    Retrieves the most relevant text chunks based on the query with metadata.

    Args:
        query (str): The input query.
        index: The FAISS index containing the embeddings.
        chunks (List[str]): The original text chunks.
        metadata (List[Dict]): The metadata for each chunk.
        top_k (int): The number of top relevant chunks to retrieve.

    Returns:
        List[Dict]: A list of dictionaries containing chunks, metadata, and similarity scores.
    """
    # Generate embedding for the query
    query_embedding = embedding_model.encode([query], normalize_embeddings=True)
    query_embedding = np.array(query_embedding).astype('float32')

    # Search for the most similar embeddings in the index
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, chunk_index in zip(scores[0], indices[0]):
        results.append({
            "chunk": chunks[chunk_index],
            "score": float(score),
            "source_file": metadata[chunk_index]["source_file"]
        })

    return results

def generate_answer_stream(question: str, retrieved_chunks: list[dict]) -> str:
    """
    Generates an answer to the question based on the retrieved chunks using a language model.

    Args:
        question (str): The input question.
        retrieved_chunks (List[Dict]): A list of dictionaries containing chunks, metadata, and similarity scores.

    Returns:
        str: The generated answer.
    """
    context = "\n\n".join([ f"Source {i+1} ({item['source_file']}): \n{item['chunk']}"
                           for i, item in enumerate(retrieved_chunks)])
    system_prompt = """
            You are a helpful RAG assistant that provides answers based on the provided context.
            Answer the question using the context provided. If the answer is not contained within the context, 
            respond with: "I could not find that in the provided documents."
            Be clear, simple and helpful
            """
           
    user_prompt = f"""
            Context: {context}
            Question: {question}
            Answer:
        """
    stream = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=500,
        temperature=0.3,
        stream=True,
    )

    full_answer = " "

    print("\nAnswer: ", end="", flush=True)

    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta

            if "content" in delta:
                token = delta.content
                if token is not None:
                    full_answer += token
                    print(token, end="", flush=True)
    
    print("\n")

    return full_answer

def main():
    """
    Main function to run the RAG application.
    """
    # Load all text files from the data folder
    print("Loading all text files from the data folder...")
    files_content = load_all_files("data")
    
    if not files_content:
        print("No text files found in the data folder.")
        return
    
    print(f"Loaded {len(files_content)} file(s): {', '.join(files_content.keys())}")

    print("Splitting the text into chunks...")
    chunks, metadata = split_text_with_metadata(files_content)
    print(f"Created {len(chunks)} chunks from all files.")

    print("Creating the vector store...")
    index = create_vector_store(chunks)

    print("The RAG application is ready. You can now ask questions based on the provided documents.")
    print("Type 'exit' or 'quit' to stop the application.\n")

    while True:
        question = prompt("Enter your question: ")

        if question.lower() in ["exit", "quit"]:
            print("Exiting the application. Goodbye!")
            break

        print("\nRetrieving relevant chunks...")
        retrieved_chunks = retrieve_relevant_chunks_with_metadata(question, index, chunks, metadata, top_k=3)

        print("\nRetrieved Context:")
        for i, item in enumerate(retrieved_chunks, start=1):
            print(f"\nSource {i} ({item['source_file']}) | Score: {item['score']:.4f}")
            print(f"{item['chunk']}\n")

        print("Generating answer...")
        generate_answer_stream(question, retrieved_chunks)

        print("-" * 60 + "\n")

if __name__ == "__main__":
    main()