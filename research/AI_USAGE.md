# Generative AI Usage & Author Verification Ledger (ICML 2027 Compliance)

This ledger tracks all generative AI and agentic assistance from Day 1 (2026-12-28) in accordance with the ICML 2027 Policy on Use of Generative AI by Authors (`https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors`).

## 1. Scope of Agentic AI Assistance
- **Problem Formulation & Specification:** The core research question, counterfactual twin-history identification strategy (`A`, `B`, `U`), mathematical scoring definitions (`s`, `S`, `R`, `D`), legacy audit targets (`P17`, `E9-A/E10-B`, `E21`, `E23-A`), and 12-section acceptance protocol were provided to the research agent via `CENSORSHIP_RESEARCH_SPEC.md` and `CENSORSHIP_AGENT_KIT`.
- **Protocol & Experimental Code (`study-27`, `study-28`, `study-29`):** Implemented by the research agent (Antigravity / Lora) in Python/PyTorch, including automated zero-clue serialization checks, adversarial unit tests, independent aggregation oracles, and zero-dependency stdlib verifiers.
- **Execution & Statistical Aggregation:** Orchestrated by the research agent on a dedicated `4 x NVIDIA H100 80GB` GPU node with online W&B tracking and deterministic raw-observation archiving.
- **Manuscript Drafting & Figures (`paper/unified/`):** LaTeX text, tables, vector-outlined Type-1 PDF plots, `claims.csv`, `legacy_map.csv`, and `related_work.csv` were drafted and cross-checked programmatically by the research agent.
- **Models Used as Experimental Objects vs. Judges:** All language models evaluated inside `E38–E44` are experimental subjects documented with exact model identifiers, dtypes, and decoding parameters. In `E44`, deterministic rule/lexical adjudication is separated from blind human verification sheets prepared for the author; no synthetic human-annotator agreement numbers are fabricated.

## 2. Mandatory Human Author Verification Checklist Before ICML 2027 Submission
The research agent explicitly records that the following steps **have NOT been performed on the author's behalf** and require personal verification by the human author prior to OpenReview submission (Abstract deadline: January 14, 2027 AoE; Full Paper deadline: January 22, 2027 AoE):
1. **Personal Inspection of Primary Claims & `claims.csv`:** Verify every main-text claim in `paper/unified/main.pdf` and `paper/unified/claims.csv` against `verify_all.py` and the independent oracle `study-29/e45_independent_oracle.py`.
2. **Blind Human Adjudication Sample (`E44`):** Complete or review the 2-reader blind annotation packet (`author_annotation_kit/` outside the Git tree) for natural-language and multilingual observational responses before claiming human-validated inter-rater agreement in camera-ready/submission text.
3. **Bibliographic Spot-Check:** Confirm exact bibliographic metadata and publication status of late-2026 arXiv preprints in `paper/unified/references.bib` (`Kaleem 2026`, `Borisiuk et al. 2026`, `Song et al. 2026`, `Dahal et al. 2026`, `Wang et al. 2026`, `Alagharu et al. 2026`, `Frank 2026`).
4. **Double-Blind PDF & Anonymous Supplementary Archive Check:** Inspect `paper/unified/main_blind.pdf` (`pdftotext` + PDF metadata) and the standalone anonymous archive (`anonymous_icml2027_supplement.tar.zst`) to confirm zero author-identifying metadata, URLs, or git history prior to uploading to OpenReview.
5. **OpenReview Submission & Authorship Sign-Off:** Submit the abstract, author list, AI Disclosure Statement, and blind PDF directly in OpenReview under the author's own account.
