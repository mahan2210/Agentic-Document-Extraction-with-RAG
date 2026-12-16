md_content = """#  Agentic Document Extraction for RAG
  
**Topic:** Combining LandingAI Agentic Document Extraction (ADE) with Retrieval-Augmented Generation (RAG) for Visually Grounded Question Answering

---

## 1. Why This Workflow Matters (Problem & Motivation)

Traditional keyword search fails on complex, dense documents—such as Apple's 74-page SEC Form 10-K filing—due to three fundamental limitations:

1. **Semantic Mismatch:** Searching for *"Revenue"* misses sections phrased as *"net sales"* despite identical financial meaning.
2. **Context Blindness:** A common term appearing dozens of times cannot be ranked by relevance without understanding the intent behind a user's question.
3. **Information Fragmentation:** Answering broad analytical questions (e.g., summarizing business risks or comparing multi-year segment performance) requires synthesizing scattered paragraphs and financial tables across multiple pages.

### The Core Solution
Combine **LandingAI's Agentic Document Extraction (ADE)** with **Retrieval-Augmented Generation (RAG)** to convert raw PDFs into clean, layout-aware, visually grounded chunks that an LLM can retrieve, synthesize, and verify with exact spatial traceability.

---

## 2. End-to-End Pipeline Architecture

```text
Raw PDF (Apple 10-K, 74 Pages)
        │
        ▼
[Phase 1: LandingAI ADE Parsing] ──► Structured Markdown (.md) + Metadata (.json)
        │                              (chunk_id, chunk_type, text, bbox, page)
        ▼
[Phase 2: Embedding & Ingestion] ──► OpenAI text-embedding-3-small + ChromaDB
        │                              (Persistent vector store: 453 chunks)
        ▼
[Phase 3: Retrieval & Grounding] ──► Similarity Thresholding + Metadata Filtering
        │                              + Bounding-Box Image Cropping
        ▼
[Phase 4: RAG Synthesis Chain]   ──► LangChain Retrieval Chain + LLM (gpt-4o-mini)
                                       (Grounded multi-hop answers)