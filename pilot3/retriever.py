import os
import numpy as np
import torch
import chromadb
from chromadb.utils import embedding_functions
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, models
from sentence_transformers.util import batch_to_device

LABSE_MODEL_NAME = "sentence-transformers/LaBSE"

# Each retriever type: query encoder, knowledge-base index (a Chroma DB on HuggingFace) and
# settings. "bge" is the default; "finetuned" and "baseline" are the earlier LaBSE retrievers.
RETRIEVER_SPECS = {
    "bge": {
        "model_id": os.environ.get("BGE_MODEL_ID", "Cutting3dg3/BGE_M3_TID_d_en_el"),
        "db_repo": os.environ.get("BGE_CHROMA_DB_REPO_ID", "Cutting3dg3/bge-m3-tid-chromadb"),
        "collection": "propositions_bge_m3",
        # The model was trained on the last 5 turns (model card).
        "last_turns": 5,
        # Measured: relevant propositions at 0.20-0.32, off-topic queries at 0.49 and above.
        "max_distance": float(os.environ.get("BGE_MAX_DISTANCE", "0.45")),
    },
    "finetuned": {
        "model_id": os.environ.get("FINETUNED_MODEL_ID", "Cutting3dg3/LaBSE-TID"),
        "db_repo": os.environ.get("CHROMA_DB_REPO_ID", "Cutting3dg3/labse-tid-chromadb"),
        "collection": "propositions_VS",
        "last_turns": None,
        "max_distance": 0.60,
    },
    "baseline": {
        "model_id": LABSE_MODEL_NAME,
        "db_repo": os.environ.get("CHROMA_DB_REPO_ID", "Cutting3dg3/labse-tid-chromadb"),
        "collection": "propositions_VS",
        "last_turns": None,
        "max_distance": 0.60,
    },
}

_device = "cuda" if torch.cuda.is_available() else "cpu"
# On the GPU, run the query encoder in half precision: half the memory (BGE-M3 ~1.1 GB instead
# of ~2.3 GB), same results to about 3 decimals. Set RETRIEVER_FP16=0 to keep fp32.
_fp16 = _device == "cuda" and os.environ.get("RETRIEVER_FP16", "1") == "1"


def _load_bge_m3(model_id: str) -> SentenceTransformer:
    """Load a BGE-M3 based model, also with sentence-transformers < 6.

    The model was saved with sentence-transformers 6, whose modules.json the pinned 5.x cannot
    read. The architecture is fixed (encoder, CLS pooling, normalization), so build it directly.
    """
    try:
        return SentenceTransformer(model_id, device="cpu")
    except ModuleNotFoundError:
        path = snapshot_download(model_id)
        return SentenceTransformer(modules=[
            models.Transformer(path, max_seq_length=512),
            models.Pooling(1024, pooling_mode="cls"),
            models.Normalize(),
        ], device="cpu")


class Retriever:
    def __init__(self, retriever_type: str = "bge", n_results: int = 10):
        spec = RETRIEVER_SPECS[retriever_type]
        self.n_results = n_results
        self.tag = retriever_type
        self.max_distance = spec["max_distance"]
        self.last_turns = spec["last_turns"]
        self.separator = " [SEP] "

        # Load on the CPU and convert there, so the fp32 weights never take GPU memory
        # (matters on 24 GB cards shared with vLLM).
        if retriever_type == "bge":
            self.model = _load_bge_m3(spec["model_id"])
        else:
            self.model = SentenceTransformer(spec["model_id"], device="cpu")
        if _fp16:
            self.model.half()
        self.model.to(_device)
        print(f"[RETRIEVER:{retriever_type}] {spec['model_id']} on {_device}"
              f"{' (fp16)' if _fp16 else ''}")
        # Long contexts keep the most recent turns.
        self.model.tokenizer.truncation_side = "left"

        db_path = snapshot_download(repo_id=spec["db_repo"], repo_type="dataset")
        client = chromadb.PersistentClient(path=db_path)
        if retriever_type == "bge":
            # Queried with our own embeddings only, so the stored embedding function is unused.
            self.collection = client.get_collection(name=spec["collection"])
        else:
            self.collection = client.get_or_create_collection(
                name=spec["collection"],
                # Required by the collection's config but unused (we pass query embeddings):
                # keep it on the CPU so it takes no GPU memory.
                embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=LABSE_MODEL_NAME, device="cpu"
                ),
            )

    def generate_embedding(self, text: list[str]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            features = self.model.tokenize(text)
            features = batch_to_device(features, _device)
            embedding = self.model(features)["sentence_embedding"]
        return embedding.detach().float().cpu().squeeze().numpy()

    def retrieve(self, dialog_history: list[str], n_results: int = None) -> dict:
        turns = dialog_history[-self.last_turns:] if self.last_turns else dialog_history
        text = [self.separator.join(turns)]

        tag = self.tag
        print(f"\n[RETRIEVER:{tag}] Input query:\n  {text[0]}")

        embedding = self.generate_embedding(text)
        raw = self.collection.query(
            query_embeddings=[embedding],
            n_results=n_results or self.n_results,
            include=["documents", "distances"],
        )

        raw_docs = raw.get("documents", [[]])[0]
        raw_dists = raw.get("distances", [[]])[0]

        docs, dists = [], []
        seen = set()
        for doc, dist in zip(raw_docs, raw_dists):
            if dist > self.max_distance:
                continue
            if doc in seen:
                continue
            seen.add(doc)
            docs.append(doc)
            dists.append(dist)

        print(
            f"\n[RETRIEVER:{tag}] Kept {len(docs)} of {len(raw_docs)} documents "
            f"(distance<={self.max_distance}, deduplicated):"
        )
        for i, (doc, dist) in enumerate(zip(docs, dists)):
            print(f"  [{i + 1}] distance={dist:.4f} | {doc}")

        # The collections use cosine space, so distance = 1 - cosine similarity.
        sims = [1.0 - d for d in dists]
        return {"documents": [docs], "distances": [dists], "similarities": [sims]}
