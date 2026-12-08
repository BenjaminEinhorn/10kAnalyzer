# Filing Lens

Filing Lens is a local browser app for exploring financial filings. Add 10-Ks, 10-Qs, or other reports, ask a question in plain English, and open the matching passages to verify the source.

## Get started

Use Python 3.11 or 3.12. A virtual environment keeps these dependencies separate from other projects.

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python 10kAnalyzer.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe 10kAnalyzer.py
```

Open [Filing Lens](http://127.0.0.1:8001) in your browser. Choose **Load sample filing** to try a fictional annual report, or choose **Add documents** to upload your own. Choose a filing in the search dropdown to limit the results to that report.

Keep the launcher terminal open while using the app. On WSL, run the Linux commands in a regular WSL terminal. The launcher checks that it can listen on port 8001 and reports any startup error in the terminal. If port 8001 is in use, append `--port 8002` to the launch command and open `http://127.0.0.1:8002`.

The app supports PDF, TXT, and Markdown files up to 25 MB each. PDFs need selectable text. Citations show the PDF page or the passage number for text files. Adding the same file twice keeps one copy in the library.

## Import from SEC EDGAR

Open **SEC filings** and add each company by name, ticker, or SEC Central Index Key (CIK). Browse the combined list or filter by company and filing type. Check the filings you want to keep and choose **Import selected**. Use **Ask your filings** to search the imported documents. The app imports the primary document from recent 10-K, 10-Q, 8-K, 20-F, 40-F, and 6-K filings, including amendments. Imported filings are searchable in the same library as uploaded files, with links back to the original on SEC.gov.

Public EDGAR access requires an internet connection and an identifying user agent. Enter a contact email in the importer, or set `SEC_EDGAR_USER_AGENT` to a value such as `Filing Lens research contact@example.com` before launching the app to skip the email field. The SEC receives this value in the request header. [SEC EDGAR API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [SEC fair access guidance](https://www.sec.gov/about/developer-resources)

## Search and storage

Filing Lens combines BM25 keyword search from SQLite FTS5 with local BGE embeddings ranked by cosine similarity in FAISS. Reciprocal rank fusion combines the two rankings. The first search downloads the embedding model and builds the index. Large libraries can take longer to index. If the embedding model is unavailable, the app labels results as **Keyword search**.

The document library, passage text, and FAISS index are stored in `.filing-lens/library.sqlite3`. The model cache is stored alongside the database. Files added or removed are reflected in keyword search immediately, and the FAISS index is rebuilt on the next search. Set `FINANCE_RAG_DATA_DIR` to store the library in a different location. The app runs on the local loopback interface and is designed for a single user.

## Optional AI answers

Filing Lens works without an API key and returns excerpts with linked source citations. To enable generated answers, set `OPENAI_API_KEY` in the terminal before launching, then select **Generate an AI answer** in the app. This sends the question and retrieved passages to OpenAI. Set `OPENAI_MODEL` to choose a different model from the default, `gpt-4.1-mini`.
