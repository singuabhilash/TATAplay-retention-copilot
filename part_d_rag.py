"""Part D task 4: retrieval-augmented policy assistant. Run: python part_d_rag.py
Chunk -> embed (all-MiniLM-L6-v2) -> store in an in-memory ChromaDB (cosine) -> retrieve -> grounded answer via the mock LLM."""
import glob
import os
import re

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

import llm_client
import mock_llm

FALLBACK = "I don't have enough information to answer that."
GROUNDED = ("POLICY ASSISTANT. Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters starting every size-overlap characters.
    A start is used only while start + overlap < len(text), so no chunk is only already-covered text."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_policy_chunks(size=400, overlap=60):
    """Chunk the five policy files; return (ids, texts, metadatas)."""
    ids, texts, metas = [], [], []
    for path in sorted(glob.glob("data/policies/*.txt")):
        name = os.path.basename(path)
        text = open(path, encoding="utf-8").read().strip()
        for i, c in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{name}::{i}"); texts.append(c); metas.append({"source": name, "chunk": i})
    return ids, texts, metas


def make_embedder():
    """Return (embedding function, label). Uses sentence-transformers; set RAG_EMBEDDER=onnx (or fall back automatically) for Chroma's ONNX build of the same model."""
    if os.environ.get("RAG_EMBEDDER", "").lower() != "onnx":
        try:
            return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"), "SentenceTransformerEmbeddingFunction"
        except Exception as exc:
            print("sentence-transformers unavailable, using ONNXMiniLM_L6_V2:", type(exc).__name__)
    return embedding_functions.ONNXMiniLM_L6_V2(), "ONNXMiniLM_L6_V2"


EF, EF_NAME = make_embedder()


def build_collection(size=400, overlap=60, name="policies"):
    """Build an in-memory Chroma collection with COSINE distance (set explicitly) and return it with its chunk count."""
    client = chromadb.Client()
    try:
        col = client.create_collection(name, embedding_function=EF, configuration={"hnsw": {"space": "cosine"}})
    except (TypeError, ValueError):                              # older Chroma builds
        col = client.create_collection(name, embedding_function=EF, metadata={"hnsw:space": "cosine"})
    ids, texts, metas = load_policy_chunks(size, overlap)
    col.add(ids=ids, documents=texts, metadatas=metas)
    return col, len(ids)


def retrieve(query, k=3, col=None):
    """Return the k nearest chunks as dicts with source, similarity (= 1 - cosine distance) and text."""
    col = col if col is not None else COLLECTION
    r = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def _messages(system, question, hits):
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    return [{"role": "system", "content": system}, {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]


def answer(question, threshold, col=None, grounded=True):
    """Answer from retrieved policy chunks. Below the threshold the fallback sentence is returned WITHOUT calling the model."""
    hits = retrieve(question, 3, col)
    if grounded and hits[0]["similarity"] < threshold:
        return FALLBACK, [h["source"] for h in hits]
    text = llm_client.call_llm(_messages(GROUNDED if grounded else UNGROUNDED, question, hits))
    return text, [h["source"] for h in hits]


def squash(s):
    """Collapse whitespace so a fact split by a chunk boundary or a line break can still be matched."""
    return re.sub(r"\s+", " ", s).strip().lower()


def keyword_top1(question, policies):
    """Keyword baseline: the policy file sharing the most non-stop words with the question (ties -> alphabetically first)."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    score = {n: len(q & (set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP)) for n, t in sorted(policies.items())}
    return max(score, key=lambda n: (score[n], -sorted(score).index(n)))


COLLECTION, N_CHUNKS = build_collection()

if __name__ == "__main__":
    print("embedding function:", EF_NAME)
    print("(a) chunks per file:", {s: sum(1 for m in load_policy_chunks()[2] if m["source"] == s) for s in sorted({m['source'] for m in load_policy_chunks()[2]})}, "| total", N_CHUNKS)
    ev = pd.read_csv("data/raw/policy_eval.csv").fillna("")
    ans = ev[ev["expected_file"] != ""]
    unans = ev[ev["expected_file"] == ""]
    policies = {os.path.basename(p): open(p, encoding="utf-8").read() for p in glob.glob("data/policies/*.txt")}

    top = {q: retrieve(q, 3) for q in ev["question"]}
    hit3 = sum(any(h["source"] == f for h in top[q]) for q, f in zip(ans["question"], ans["expected_file"]))
    hit1 = sum(top[q][0]["source"] == f for q, f in zip(ans["question"], ans["expected_file"]))
    a_sims = [top[q][0]["similarity"] for q in ans["question"]]
    u_sims = [top[q][0]["similarity"] for q in unans["question"]]
    kw = sum(keyword_top1(q, policies) == f for q, f in zip(ans["question"], ans["expected_file"]))
    print(f"(c) answerable: top-3 file hits {hit3}/12, top-1 file {hit1}/12")
    print(f"    answerable top-1 similarity {min(a_sims):.3f} to {max(a_sims):.3f} (mean {sum(a_sims) / 12:.3f})")
    print("    unanswerable top-1 similarity:", [round(s, 3) for s in u_sims])
    print(f"    keyword baseline top-1: {kw}/12")
    for q, s in zip(unans["question"], u_sims):
        print(f"      {s:.3f}  {q}")

    lo, hi = min(a_sims), max(u_sims)
    THRESH = (lo + hi) / 2
    print(f"(d) threshold = midpoint({lo:.3f}, {hi:.3f}) = {THRESH:.3f} | margin to each side: {(lo - hi) / 2:.3f}")

    rows = {}
    for mode in ("grounded", "ungrounded"):
        mock_llm.reset(); llm_client.reset_stats()
        rows[mode] = [answer(q, THRESH, grounded=(mode == "grounded"))[0] for q in ev["question"]]
    ev["top1_source"] = [top[q][0]["source"] for q in ev["question"]]
    ev["top1_similarity"] = [round(top[q][0]["similarity"], 4) for q in ev["question"]]
    ev["hit_at_3"] = [any(h["source"] == f for h in top[q]) if f else "" for q, f in zip(ev["question"], ev["expected_file"])]
    ev["grounded_answer"], ev["ungrounded_answer"] = [" ".join(a.split()) for a in rows["grounded"]], rows["ungrounded"]
    ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)
    ok = sum(squash(f) in squash(a) for f, a in zip(ans["expected_fact"], ev.loc[ans.index, "grounded_answer"]))
    fb = sum(a == FALLBACK for a in ev.loc[unans.index, "grounded_answer"])
    print(f"    grounded answers containing the expected fact: {ok}/12 | unanswerable given the fallback: {fb}/4")
    print("    ungrounded: distinct answers over 16 questions =", len(set(rows["ungrounded"])))

    # (e) chunk size
    col2, n2 = build_collection(200, 30, "policies_small")
    in_top3 = sum(any(squash(f) in squash(h["text"]) for h in retrieve(q, 3, col2)) for q, f in zip(ans["question"], ans["expected_fact"]))
    in_top3_base = sum(any(squash(f) in squash(h["text"]) for h in top[q]) for q, f in zip(ans["question"], ans["expected_fact"]))
    mock_llm.reset()
    g_no = sum(squash(f) in squash(answer(q, -1, col2)[0]) for q, f in zip(ans["question"], ans["expected_fact"]))
    mock_llm.reset()
    g_th = sum(squash(f) in squash(answer(q, THRESH, col2)[0]) for q, f in zip(ans["question"], ans["expected_fact"]))
    print(f"(e) 200/30: {n2} chunks | fact in top-3 chunks {in_top3}/12 (400/60: {in_top3_base}/12) | "
          f"grounded answers with fact {g_no}/12 without threshold, {g_th}/12 with threshold {THRESH:.3f}")