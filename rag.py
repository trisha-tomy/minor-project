"""
SPIRAL — rag.py
================
Corrected KnowledgeRetrievalSystem using the ACTUAL file structures:

  Mendeley (Radiologists_Report.xlsx):
    - Columns: 'Patient ID', "Clinician's Notes"
    - 575 rows, 515 non-null notes
    - Free-text clinical findings, NO pre-labelled diagnosis column
    - Each note is indexed as-is; retrieval is by semantic similarity
      to the detected lesion label

  PARROT (PARROT_v1_0.jsonl):
    - Keys: no, language, modality, area, report, translation, icd,
            contributor_code, country, subspecialty
    - 'report' = original language text
    - 'translation' = English translation (USE THIS)
    - 217 spine-area records (lumbar spine, cervical spine, thoracic spine etc.)
    - Used for style injection (few-shot examples of radiological writing)

Usage:
    from rag import KnowledgeRetrievalSystem
    kb = KnowledgeRetrievalSystem()
    context   = kb.retrieve_similar_cases("Foraminal stenosis")
    style_ex  = kb.style_examples
"""

import os
import json
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


class KnowledgeRetrievalSystem:
    """
    RAG system built from the two actual datasets.

    Mendeley notes → vector store for clinical grounding
    PARROT translations → few-shot style examples
    """

    def __init__(
        self,
        mendeley_xlsx: str = "Radiologists_Report.xlsx",
        parrot_jsonl: str  = "PARROT_v1_0.jsonl",
        k: int = 3
    ):
        self.k = k
        self.vector_store  = None
        self.style_examples = ""

        self._load_mendeley(mendeley_xlsx)
        self._load_parrot(parrot_jsonl)

    # ── 1. Mendeley ───────────────────────────────────────

    def _load_mendeley(self, path: str):
        if not os.path.exists(path):
            print(f"⚠️  Mendeley file not found: {path}. Using mock KB.")
            self._create_mock_kb()
            return

        print(f"📚 Loading Mendeley notes from {path}...")
        df = pd.read_excel(path)

        # Actual columns: 'Patient ID', "Clinician's Notes"
        # Drop rows where notes are NaN
        df = df.dropna(subset=["Clinician's Notes"])
        df["Clinician's Notes"] = df["Clinician's Notes"].astype(str).str.strip()
        df = df[df["Clinician's Notes"] != ""]

        # Each document = the raw clinician note, stored exactly as-is
        # Metadata carries patient_id so we can trace back if needed
        docs = []
        for _, row in df.iterrows():
            docs.append(Document(
                page_content=str(row["Clinician's Notes"]),
                metadata={"patient_id": str(row["Patient ID"])}
            ))

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Build FAISS index in batches of 50 to avoid any rate limits
        # if someone later swaps in a cloud embedding model
        print(f"   Embedding {len(docs)} notes in batches...")
        batch_size = 50
        self.vector_store = None
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i + batch_size]
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(batch, embeddings)
            else:
                self.vector_store.add_documents(batch)
            print(f"   Batches done: {min(i+batch_size, len(docs))}/{len(docs)}")

        print(f"✅ Indexed {len(docs)} Mendeley clinical notes.")

    # ── 2. PARROT ─────────────────────────────────────────

    def _load_parrot(self, path: str):
        if not os.path.exists(path):
            print(f"⚠️  PARROT file not found: {path}. Using fallback style.")
            self.style_examples = (
                "FINDINGS: Disc bulge at L4-L5 level compressing the thecal sac. "
                "Neural foraminal narrowing noted bilaterally.\n"
                "IMPRESSION: Degenerative disc disease with mild canal stenosis."
            )
            return

        print(f"🎨 Loading PARROT style examples from {path}...")

        spine_keywords = [
            "spine", "lumbar", "cervical", "thoracic",
            "vertebr", "disc", "spinal", "lumbar spine",
            "cervical spine", "thoracic spine"
        ]

        spine_reports = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                area        = r.get("area", "").lower()
                modality    = r.get("modality", "")
                translation = r.get("translation", "").strip()

                # Keep only:
                # - Spine-area reports (area contains any spine keyword)
                # - MR modality (closest to your MRI/X-ray use case)
                # - Has an English translation
                is_spine = any(kw in area for kw in spine_keywords)
                is_mr    = modality == "MR"
                has_en   = bool(translation)

                if is_spine and is_mr and has_en:
                    spine_reports.append(translation)

        if not spine_reports:
            print("⚠️  No spine MR reports found in PARROT. Using fallback style.")
            self.style_examples = "FINDINGS: unremarkable. IMPRESSION: No acute abnormality."
            return

        # Sample up to 3 for the few-shot prompt
        # Use fixed indices so output is reproducible across runs
        indices = [0, len(spine_reports)//2, -1]
        selected = [spine_reports[i] for i in indices if abs(i) < len(spine_reports)]
        self.style_examples = "\n---\n".join(selected)
        print(f"✅ Loaded {len(spine_reports)} spine MR reports from PARROT. "
              f"Using {len(selected)} as style examples.")

    # ── 3. Retrieval ──────────────────────────────────────

    def retrieve_similar_cases(self, diagnosis: str, k: int = None) -> str:
        """
        Retrieve the top-k Mendeley notes most semantically similar
        to the detected diagnosis label.

        The query is the diagnosis string itself (e.g. "Foraminal stenosis").
        FAISS finds the notes whose embeddings are closest to that query.
        This works because the Mendeley notes contain the same clinical
        terminology as the diagnosis labels.

        Args:
            diagnosis: Label from the vision model
                       ("Foraminal stenosis" / "Spondylolysthesis" /
                        "Vertebral collapse")
            k:         Number of results (default from __init__)

        Returns:
            Concatenated note texts as a single string for prompt injection
        """
        if self.vector_store is None:
            return "No knowledge base available."

        k = k or self.k
        results = self.vector_store.similarity_search(diagnosis, k=k)
        return "\n\n---\n\n".join(
            f"[Case {i+1}]\n{doc.page_content}"
            for i, doc in enumerate(results)
        )

    # ── 4. Mock fallback (no files present) ───────────────

    def _create_mock_kb(self):
        mock_notes = [
            "Foraminal stenosis at L4-L5. Hypertrophy of ligamentum flavum "
            "causing neural foraminal narrowing. Left L5 nerve root affected.",

            "Grade 1 anterolisthesis of L4 on L5. Disc height loss at L4-L5. "
            "Spondylolysthesis with mild canal compromise.",

            "Anterior wedge compression fracture of T12. Posterior cortex intact. "
            "No retropulsion into the canal. Vertebral collapse.",
        ]
        docs = [Document(page_content=n) for n in mock_notes]
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = FAISS.from_documents(docs, embeddings)
        print("✅ Mock knowledge base created.")