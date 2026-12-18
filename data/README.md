# Data

The papers and the files made from them are not uploaded to GitHub, because the papers may be copyrighted. After cloning, these folders are empty and you fill them yourself.

| Folder | What goes in it | Created by |
|---|---|---|
| `raw/` | Research papers as `.pdf`, `.txt` or `.md` files | You |
| `processed/` | `chunks.jsonl`: the papers' text, split into chunks of up to 800 characters, each with its paper title and page number | `src/ingest.py` |
| `embeddings/` | `vector_store.json`: the chunks and their embeddings, which both agents search | `src/embed_chunks.py` |

## Adding papers

1. Put the files in `raw/`. Other formats, such as `.docx`, are ignored.
2. Name each file after the paper's title. The file name appears in citations and helps decide which questions are in scope.
3. Make sure Ollama is running, then build the index from the project's main folder:

   ```bash
   python src/embed_chunks.py
   ```

This runs both steps and replaces the old `processed/` and `embeddings/` files. Run it again whenever you add or remove papers, or change the chunk size or embedding model in `src/settings.py`. Restart the app afterwards.

Scanned PDFs without selectable text will not work, because the text is read directly from the file.

The list of papers used in this project is in the [main README](../README.md#papers-used).
