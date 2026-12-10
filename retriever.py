import os
from dotenv import load_dotenv
from pathlib import Path
from dataclasses import dataclass
import re
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

@dataclass
class Chunk:
    doc_id: str
    overview: str
    section: str | None
    text: str

@dataclass
class RetrieverState:
    model: SentenceTransformer
    chunks: list[Chunk]
    embeddings: np.ndarray

def split_massive_block(block: str, max_chars: int = 700) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    return [line.strip() for line in block.splitlines() if line.strip()]

def chunk_markdown_file(file_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file in sorted(file_dir.glob("*.md")):
        if file.is_file():
            raw = file.read_text(encoding="utf-8")
            raw_splits = [block.strip() for block in raw.split("\n\n")[1:]]
            for block in raw_splits:
                new_block = split_massive_block(block)
                for item in new_block:
                    doc_id = file.stem
                    overview = raw_splits[0].split("\n")[0][2:].strip()
                    if block == raw_splits[0]:
                        section = None
                    else:
                        section = re.match(r"^##\s+(\d+)\b", block).group(1)
                    text = item
                    chunks.append(Chunk(doc_id=doc_id, overview=overview, section=section, text=text))
    return chunks

def _format_embedding_text(chunk: Chunk) -> str:
    header = f"{chunk.overview} — Section {chunk.section}" if chunk.section else chunk.overview
    return f"{header}\n{chunk.text}"

def build_retriever(policies_dir: Path) -> RetrieverState:
    chunks = chunk_markdown_file(policies_dir)
    model = SentenceTransformer(MODEL_NAME)
    embeddings: np.ndarray = model.encode(
        [_format_embedding_text(c) for c in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return RetrieverState(model=model, chunks=chunks, embeddings=embeddings)


# Test to confirm that all chunks are within token length limit
def check_chunk_token_length(r: RetrieverState):
    for i, text in enumerate(c.text for c in r.chunks):
        token_count = len(r.model.tokenizer.tokenize(text)) + 2
        if token_count > r.model.max_seq_length:
            print(f"WARNING: chunk {i} ({r.chunks[i].doc_id} #{r.chunks[i].section}) has ~{token_count} tokens (> {r.model.max_seq_length})")


def retrieve_top_k(
        question: str,
        retriever: RetrieverState,
        top_k: int =5,
) -> list[tuple[Chunk, float]]:
    query_vec: np.ndarray = retriever.model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    scores = retriever.embeddings @ query_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(retriever.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]