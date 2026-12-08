# PolicyPulse: GDPR RAG Assistant

PolicyPulse answers questions about GDPR documents. You upload a PDF, ask a question in plain English, and get an answer built only from that document, the passages the answer came from, and a second check that marks the answer VERIFIED or WARNING.

Team project. Built with Python, LangChain, ChromaDB, HuggingFace embeddings, Groq LLaMA 3.3 70B and Gradio.

## How it works

1. The PDF is loaded with PyPDFLoader.
2. The text is split into chunks of 500 tokens with 50 tokens of overlap. Each chunk keeps its chunk id and page number.
3. Chunks are embedded with `all-MiniLM-L6-v2` and stored in ChromaDB with cosine distance.
4. The question is embedded and the 5 closest chunks are retrieved. Duplicate chunks are dropped, and any chunk below 0.5 cosine similarity is filtered out. If nothing passes, the app answers "No strongly relevant GDPR text found" instead of guessing.
5. Groq `llama-3.3-70b-versatile` at temperature 0 writes the answer, with instructions to use only the retrieved context and to cite only article numbers that appear in it.
6. A second LLM call checks the answer against the same context and returns `VERIFIED` (fully supported) or `WARNING` (possible hallucination).
7. The interface shows the answer, the verification status, and every retrieved chunk with its page number and cosine similarity.

Pipeline: PDF -> chunking -> embeddings -> ChromaDB -> retrieval -> LLM answer -> fact check.

## What is in the repo

| Path | What it is |
| --- | --- |
| `app.py` | The Gradio app: upload, question, answer, verification, retrieved chunks |
| `requirements.txt` | The packages the app needs |
| `data/GDPR.pdf` | The GDPR document used in the demo |
| `PolicyPulse_Demo.mp4` | Screen recording of the app answering questions |
| `notebook/PolicyPulse_GDPR_RAG.ipynb` | The working Colab notebook the app came from |
| `docs/Project_Documentation.pdf` | Project documentation and team feedback |
| `docs/PolicyPulse_Presentation.pdf` | Project presentation: problem, architecture, steps, conclusion |
| `docs/EDPB_Guidelines.pdf` | European Data Protection Board material used as background |

## How to run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
python app.py
```

`app.py` reads the key from the `GROQ_API_KEY` environment variable. Gradio opens a local page, and also prints a public share link.

## Notes

- Retrieval uses cosine similarity with a 0.5 threshold, not MMR. The chunk filtering and the threshold are in `ask_gdpr_question`.
- The verification step is a second LLM call, so an answer marked WARNING means the checker did not find full support for it in the retrieved text, not that the answer is wrong.

## Credits

Team project by Badr Ahmed Taha, Hazem Mahmoud Abdelsalam, Mahmoud Khamis Bilal, Ahmed Amr Saleh Khalifa, Rahaf Ehab and Rana Yasser.

A teammate's copy of the same project is at [Haz3m-m7hmoud/PolicyPulse-GDPR-RAG](https://github.com/Haz3m-m7hmoud/PolicyPulse-GDPR-RAG).
