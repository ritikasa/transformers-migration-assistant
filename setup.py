
from pathlib import Path

import pandas as pd
import numpy as np
import faiss
import requests
import torch

from langchain_text_splitters import (
    ExperimentalMarkdownSyntaxTextSplitter,
    RecursiveCharacterTextSplitter
)
from sentence_transformers import SentenceTransformer
from transformers import (
    pipeline,
    BitsAndBytesConfig,
    AutoModelForCausalLM,
    AutoTokenizer
)

import backend


def initialize():
    # Load the v5 migration guide sections
    project_dir = Path(__file__).resolve().parent

    csv_path = project_dir / "data" / "migration_guide_sections.csv"

    if not csv_path.exists():
        csv_path = Path("/content/migration_guide_sections.csv")

    if not csv_path.exists():
        raise FileNotFoundError(
            "Place migration_guide_sections.csv in data/ or /content/."
        )

    df = pd.read_csv(csv_path)

    # SentenceTransformer embedding model
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Original v5 document chunking
    markdown_splitter = ExperimentalMarkdownSyntaxTextSplitter(
        strip_headers=False
    )

    token_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        model.tokenizer,
        chunk_size=220,
        chunk_overlap=30,
        separators=["\n\n", "\n", " ", ""],
        keep_separator=True,
        strip_whitespace=False
    )

    records = []

    for row_idx, row in df.iterrows():
        text = row["text"]

        if not isinstance(text, str) or not text.strip():
            continue

        blocks = markdown_splitter.split_text(text)

        for block in blocks:
            pieces = token_splitter.split_text(block.page_content)

            for piece in pieces:
                if not piece.strip():
                    continue

                token_count = len(
                    model.tokenizer.encode(piece, truncation=False)
                )

                if token_count > 256:
                    raise ValueError("Chunk exceeds model token limit")

                records.append({
                    "text": piece,
                    "version": row["version"],
                    "document_type": row["document_type"],
                    "source_url": row["source_url"],
                    "section_path": row["section_path"],
                    "parent_row": row_idx,
                    "token_count": token_count,
                    "is_code": "Code" in block.metadata
                })

    chunks_df = pd.DataFrame(records)

    chunks_df["retrieval_text"] = (
        chunks_df["section_path"] + "\n" + chunks_df["text"]
    )

    # Original v5-only retrieval index
    enriched_embeddings = model.encode(
        chunks_df["retrieval_text"].tolist(),
        normalize_embeddings=True
    )

    enriched_index = faiss.IndexFlatIP(
        enriched_embeddings.shape[1]
    )

    enriched_index.add(
        enriched_embeddings.astype("float32")
    )

    # Original version-pinned v4.40.2 documentation
    base_url = (
        "https://raw.githubusercontent.com/huggingface/"
        "transformers/v4.40.2/docs/source/en/"
    )

    v4_files = {
        "main_classes/trainer.md": "Trainer",
        "trainer.md": "Trainer guide",
        "main_classes/tokenizer.md": "Tokenization",
        "chat_templating.md": "Chat templates",
        "preprocessing.md": "Preprocessing",
        "model_doc/auto.md": "Auto classes",
        "main_classes/model.md": "Model APIs",
        "main_classes/configuration.md": "Configuration",
        "main_classes/pipelines.md": "Pipelines",
        "training.md": "Training"
    }

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        model.tokenizer,
        chunk_size=220,
        chunk_overlap=30,
        separators=["\n\n", "\n", " ", ""]
    )

    v4_records = []
    loaded_files = []
    skipped_files = []

    for path, section in v4_files.items():
        url = base_url + path

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()

        except requests.RequestException as error:
            print(f"Skipped {path}: {error}")
            skipped_files.append(path)
            continue

        text = response.text.strip()

        if text.startswith("<!--"):
            end = text.find("-->")

            if end != -1:
                text = text[end + 3:].strip()

        document_chunks = splitter.split_text(text)

        for chunk in document_chunks:
            if not chunk.strip():
                continue

            v4_records.append({
                "text": chunk,
                "version": "v4.40.2",
                "document_type": "api_documentation",
                "source_url": url,
                "section_path": section,
                "retrieval_text": section + "\n" + chunk
            })

        loaded_files.append(path)
        print(f"Loaded {path}: {len(document_chunks)} chunks")

    if not v4_records:
        raise RuntimeError(
            "No v4 documentation was downloaded successfully."
        )

    v4_df = pd.DataFrame(v4_records)

    v4_df["retrieval_text"] = (
        v4_df["section_path"] + "\n" + v4_df["text"]
    )

    # Combine v4 and v5 documentation
    combined_df = pd.concat(
        [chunks_df, v4_df],
        ignore_index=True
    )

    # Build the combined FAISS index
    combined_embeddings = model.encode(
        combined_df["retrieval_text"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True
    )

    combined_index = faiss.IndexFlatIP(
        combined_embeddings.shape[1]
    )

    combined_index.add(
        combined_embeddings.astype("float32")
    )

    # Original Qwen2.5-Coder-7B-Instruct setup
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    coder_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        quantization_config=quantization_config,
        device_map="auto"
    )

    coder_tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-Coder-7B-Instruct"
    )

    generator = pipeline(
        "text-generation",
        model=coder_model,
        tokenizer=coder_tokenizer
    )

    # Connect notebook variables to the unchanged backend functions
    backend.model = model
    backend.chunks_df = chunks_df
    backend.enriched_index = enriched_index
    backend.combined_df = combined_df
    backend.combined_index = combined_index
    backend.generator = generator

    print("v5 chunks:", len(chunks_df))
    print("v4 chunks:", len(v4_df))
    print("FAISS chunks:", combined_index.ntotal)
    print("Files skipped:", len(skipped_files))

    return backend

