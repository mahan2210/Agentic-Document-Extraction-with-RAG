# Agentic Document Extraction for RAG

> Turn complex PDFs into **visually grounded, searchable knowledge** using LandingAI ADE, OpenAI embeddings, ChromaDB, and LangChain.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![LandingAI ADE](https://img.shields.io/badge/LandingAI-ADE-5A67D8)](https://landing.ai/)
[![Vector DB](https://img.shields.io/badge/Vector%20DB-ChromaDB-4D77CF)](https://www.trychroma.com/)
[![RAG](https://img.shields.io/badge/Architecture-RAG-16A34A)](https://python.langchain.com/)

<br/>

## Why this project

Traditional keyword search is weak on dense, layout-heavy documents. It misses semantic variants, cannot rank context by intent, and often loses the page location of an answer.

This project demonstrates an end-to-end solution:

```mermaid
flowchart LR
    A[📄 Apple 10-K PDF\n74 pages] --> B[🧠 LandingAI ADE\nVision-first parsing]
    B --> C[🧩 Layout-aware chunks\nText · Table · Figure]
    C --> D[🔢 OpenAI embeddings\ntext-embedding-3-small]
    D --> E[(🗄️ ChromaDB\nPersistent vector store)]
    F[❓ Natural-language question] --> G[🔢 Embed query]
    G --> E
    E --> H[🎯 Filter & rerank\nTop K · similarity threshold]
    H --> I[🖼️ Visual grounding\nPage + bounding box]
    H --> J[🦜 LangChain RAG chain]
    J --> K[✅ Grounded answer]
```

---

## Pipeline at a glance

```mermaid
sequenceDiagram
    participant PDF
    participant ADE
    participant Chunker
    participant Embed as OpenAI
    participant DB as ChromaDB
    participant LLM

    PDF->>ADE: Parse document
    ADE-->>Chunker: Markdown, chunks, types, bboxes, pages
    Chunker->>Chunker: Clean, merge, deduplicate
    Chunker->>Embed: Generate chunk embeddings
    Embed->>DB: Store vectors and metadata

    User->>Embed: Ask a question
    Embed->>DB: Search nearest vectors
    DB-->>User: Similar chunks + source metadata
    DB->>LLM: Inject retrieved context
    LLM-->>User: Answer grounded in the document
```

---

## What you get

| Capability | Implementation |
|---|---|
| Vision-first document parsing | LandingAI ADE |
| Layout-aware chunking | Text, table, figure, and other ADE chunk types |
| Semantic retrieval | OpenAI `text-embedding-3-small` |
| Persistent local vector search | ChromaDB |
| Hybrid filtering | Vector similarity plus chunk metadata |
| Visual traceability | Page number and normalized bounding box |
| Generated answers | LangChain retrieval chain with an OpenAI chat model |
| Reproducible preprocessing | Cached ADE output and rebuilt Chroma data |

---

## Notebooks

### 1. `doc extraction with RAG.ipynb`

The focused end-to-end lab.

```text
Import libraries
    ↓
Load pre-parsed ADE JSON and Markdown
    ↓
Create / reuse ChromaDB collection
    ↓
Embed and retrieve chunks
    ↓
Apply similarity and metadata filters
    ↓
Visualize source regions
    ↓
Generate answers with LangChain
```

Best for: learning the core RAG flow and querying an existing 10-K index.

### 2. `Doc extraction with RAG_preprocessing_step_by_step.ipynb`

The expanded, reproducible version with dedicated preprocessing steps.

| Step | Purpose | Downstream impact |
|---|---|---|
| A | Authenticate ADE | Enables parsing or a clear fallback state |
| B | Parse the PDF | Produces fresh Markdown, chunks, and cached raw output |
| C | Convert ADE output | Creates the lab's JSON and Markdown formats |
| D | Inspect chunks | Reports type and text-length distributions |
| E | Check bounding boxes | Verifies coordinates against rendered pages |
| F | Clean chunk text | Removes noise before embedding |
| G | Merge short headings and filter noise | Improves retrieval quality |
| H | Configure a cosine collection | Uses cosine similarity for ranking |
| I | Batch embeddings | Populates ChromaDB efficiently |
| J | Compare raw and cleaned retrieval | Measures preprocessing impact |

Best for: understanding and changing preprocessing behavior.

---

## Project structure

```text
.
├── apple_10k.pdf                                      # Source 10-K document
├── doc extraction with RAG.ipynb                      # Core RAG notebook
├── Doc extraction with RAG_preprocessing_step_by_step.ipynb
├── helper.py                                          # PDF, cropping, and visualization utilities
├── chroma_db/                                         # Persistent local vector database
│   └── chroma.sqlite3
├── 130fc326-21fa-4672-90a8-7c43147c87b0/              # Chroma collection storage
├── ade_outputs/                                       # Generated parse and markdown artifacts
└── README.md
```

`ade_outputs/` is created by the preprocessing notebook when output folders are initialized.

---

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

### 2. Install notebook dependencies

```bash
pip install jupyter python-dotenv openai chromadb langchain langchain-openai langchain-community landingai-ade pandas pymupdf pillow
```

### 3. Configure API keys

Create a `.env` file in the project directory:

```dotenv
VISION_AGENT_API_KEY=your_landingai_ade_key
OPENAI_API_KEY=your_openai_key
```

> The ADE key is required only when regenerating the document parse. The existing ChromaDB collection may be used for retrieval and generation without re-running ADE.

### 4. Launch Jupyter

```bash
jupyter notebook
```

Open `doc extraction with RAG.ipynb` for the shortest path, or open the preprocessing notebook for a step-by-step rebuild.

---

## Retrieval configuration

The notebook exposes the core query knobs:

```python
rag_query(
    question="What were Apple's net sales in 2023?",
    top_k=3,
    threshold=0.25,
    show_images=True,
)
```

| Setting | Effect |
|---|---|
| `top_k` | Number of closest chunks returned by vector search |
| `threshold` | Minimum accepted similarity |
| `show_images` | Crop and highlight the source page region |
| metadata filter | Restricts results by type, page, or another stored field |

Similarity is derived from vector distance:

```text
similarity = 1 - distance
```

Higher values indicate a stronger match. Start with `top_k=3` and `threshold=0.25`, then tighten or loosen based on the question and result quality.

---

## Hybrid search example

Combine semantic ranking with document structure:

```python
table_chunks = collection.query(
    query_embeddings=[query_embedding],
    n_results=5,
    where={"chunk_type": "table"},
)
```

This is useful for financial questions where tables are more reliable than surrounding narrative text.

---

## Visual grounding

Each retrieved chunk can retain:

- `chunk_id`: stable chunk identifier
- `chunk_type`: text, table, figure, and others
- `text`: extracted document content
- `bbox`: normalized `[x0, y0, x1, y1]` coordinates
- `page`: source page number

The helper utilities convert those coordinates into PDF image coordinates, crop the relevant region, and add an outline for visual verification.

```mermaid
flowchart LR
    A[Chunk metadata] --> B[Page number]
    A --> C[Normalized bbox]
    B --> D[Render PDF page]
    C --> D
    D --> E[Scale coordinates]
    E --> F[Crop + highlight]
    F --> G[Human-verifiable evidence]
```

---

## RAG generation

LangChain wraps ChromaDB as a retriever, injects retrieved chunks into a prompt, and passes the context to an LLM.

```mermaid
flowchart LR
    Q[User question] --> R[Retriever]
    R --> C[Retrieved document context]
    C --> P[ChatPromptTemplate]
    Q --> P
    P --> L[ChatOpenAI]
    L --> A[Grounded answer]
```

Generation should remain constrained by retrieved context:

```text
System: Answer only from the supplied document context.
Context: {retrieved_chunks}
Question: {user_input}
```

---

## Example questions

Try both simple fact lookups and synthesis questions:

- *What was Apple's net sales in 2023?*
- *How did iPhone net sales change year over year?*
- *What risks did Apple identify in its annual report?*
- *Summarize the report's products and services segment.*
- *Where in the source document does the answer come from?*

---

## Troubleshooting

| Problem | Check |
|---|---|
| Missing ADE key | Add `VISION_AGENT_API_KEY` to `.env` |
| Missing OpenAI key | Add `OPENAI_API_KEY` to `.env` |
| Empty or weak retrieval | Lower `threshold`, increase `top_k`, or try table filtering |
| Collection is not found | Run the setup/ingestion cells in the preprocessing notebook |
| ADE parse is unavailable | Set the preprocessing notebook to rebuild from `chroma_db` |
| PDF file not found | Run Jupyter from the project directory containing `apple_10k.pdf` |
| Package import fails | Activate the virtual environment and reinstall dependencies |

---

## Key concepts

```text
Preprocess  →  Parse, clean, split, embed, and persist
Retrieve    →  Embed the query, search vectors, and filter metadata
Generate    →  Supply verified context to an LLM
Ground      →  Link every answer back to page and bounding box
```

---

## Notes

- The Apple 10-K is a learning artifact and is included in this project.
- Do not commit real API keys or `.env` files.
- Retrieval quality depends on chunk quality, embedding quality, query design, and metadata filtering.
- Visual grounding improves auditability but should be checked against the original PDF for critical decisions.

## License

This repository is for educational use. Follow the licenses and terms of the included source document, LandingAI ADE, OpenAI, and ChromaDB.
