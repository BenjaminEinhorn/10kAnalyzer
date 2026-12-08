"""Read public filing metadata and primary documents from SEC EDGAR."""

import json
import re
from collections import OrderedDict
from html.parser import HTMLParser
from pathlib import PurePosixPath
from threading import Lock
from time import monotonic, sleep

import httpx

from documents import MAX_FILE_BYTES, MAX_TEXT_CHARS, DocumentError, chunks_from_text, extract_document

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
CIK_PATTERN = r"[0-9]{1,10}"
ACCESSION_PATTERN = r"[0-9]{10}-[0-9]{2}-[0-9]{6}"
FILING_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\.(?:html?|txt|pdf)", re.IGNORECASE)
FORMS = {"10-K", "10-Q", "8-K", "20-F", "40-F", "6-K"}
EMAIL = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}")


class EdgarError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


class Edgar:
    def __init__(self, client, contact=None):
        self.client = client
        self.contact = contact
        self._lock = Lock()
        self._next_request = 0
        self._blocked_until = 0
        self._cache = OrderedDict()

    def user_agent(self, email):
        if self.contact:
            return self.contact
        if not email or len(email) > 254 or not EMAIL.fullmatch(email):
            raise EdgarError("Enter a valid contact email for SEC requests.", 400)
        return f"Filing Lens ({email})"

    def _download(self, url, agent, accept):
        with self._lock:
            now = monotonic()
            if now < self._blocked_until:
                raise EdgarError("The SEC is limiting requests. Wait a minute and try again.", 503)
            pause = max(0, self._next_request - now)
            self._next_request = now + pause + 0.2
        sleep(pause)

        try:
            with self.client.stream("GET", url, headers={"User-Agent": agent, "Accept": accept}) as response:
                if response.status_code == 404:
                    raise EdgarError("The SEC could not find this company or filing.", 404)
                if response.status_code in {403, 429}:
                    with self._lock:
                        self._blocked_until = monotonic() + 60
                    raise EdgarError(
                        "The SEC declined the request. Check your contact email and try again in a minute.", 503
                    )
                response.raise_for_status()
                body = bytearray()
                for block in response.iter_bytes():
                    if len(body) + len(block) > MAX_FILE_BYTES:
                        raise EdgarError("This SEC document exceeds the 25 MB import limit.", 413)
                    body.extend(block)
                return bytes(body), response.encoding
        except httpx.HTTPError as error:
            raise EdgarError("Could not reach the SEC. Try again in a moment.") from error

    def _json(self, url, agent, ttl):
        with self._lock:
            cached = self._cache.get(url)
            if cached and cached[0] > monotonic():
                self._cache.move_to_end(url)
                return cached[1]
        body, _ = self._download(url, agent, "application/json")
        try:
            data = json.loads(body)
        except (ValueError, UnicodeError) as error:
            raise EdgarError("The SEC returned an unreadable filing list.") from error
        if not isinstance(data, dict):
            raise EdgarError("The SEC returned an unreadable filing list.")
        with self._lock:
            self._cache[url] = (monotonic() + ttl, data)
            self._cache.move_to_end(url)
            if len(self._cache) > 64:
                self._cache.popitem(last=False)
        return data

    def _submissions(self, cik, agent):
        return self._json(f"{SUBMISSIONS}/CIK{int(cik):010d}.json", agent, ttl=300)

    def companies(self, query, agent):
        query = query.strip().casefold()
        if not query:
            raise EdgarError("Enter a company name, ticker, or CIK.", 400)
        if re.fullmatch(CIK_PATTERN, query):
            cik = int(query)
            if not cik:
                return []
            company = self._submissions(cik, agent)
            tickers = company.get("tickers") or []
            return [{"cik": cik, "name": company["name"], "ticker": tickers[0] if tickers else ""}]

        matches = []
        ticker_query = query.replace(".", "-")
        for company in self._json(TICKERS_URL, agent, ttl=86400).values():
            ticker = company["ticker"].casefold()
            name = company["title"].casefold()
            if ticker_query == ticker:
                rank = 0
            elif query == name:
                rank = 1
            elif name.startswith(query) or ticker.startswith(ticker_query):
                rank = 2
            elif query in name:
                rank = 3
            else:
                continue
            matches.append((rank, company["ticker"], company))
        matches.sort(key=lambda item: item[:2])
        return [
            {"cik": company["cik_str"], "name": company["title"], "ticker": ticker}
            for _, ticker, company in matches[:10]
        ]

    def filings(self, cik, agent):
        submissions = self._submissions(cik, agent)
        try:
            name = submissions["name"]
            recent = submissions["filings"]["recent"]
            entries = zip(recent["accessionNumber"], recent["form"], recent["filingDate"], recent["primaryDocument"])
            filings = []
            for accession, form, filed, primary in entries:
                if (form.removesuffix("/A") not in FORMS
                        or not re.fullmatch(ACCESSION_PATTERN, accession)
                        or not FILING_NAME.fullmatch(primary)):
                    continue
                archive = f"{ARCHIVES}/{cik}/{accession.replace('-', '')}"
                filings.append({
                    "accession": accession, "form": form, "filed": filed, "primary": primary,
                    "source_url": f"{archive}/{primary}", "company": name,
                })
            filings.sort(key=lambda filing: (filing["filed"], filing["accession"]), reverse=True)
            return {"name": name, "filings": filings}
        except (KeyError, AttributeError, TypeError) as error:
            raise EdgarError("The SEC returned an unreadable filing list.") from error

    def passages(self, filing, agent):
        data, encoding = self._download(filing["source_url"], agent, "text/html, text/plain, application/pdf")
        extension = PurePosixPath(filing["primary"]).suffix.lower()
        if extension == ".pdf":
            return extract_document(filing["primary"], data)
        try:
            text = data.decode(encoding or "utf-8")
        except (UnicodeDecodeError, LookupError):
            text = data.decode("cp1252", errors="replace")
        if extension in {".html", ".htm"}:
            parser = FilingHTML()
            parser.feed(text)
            parser.close()
            text = "".join(parser.parts).replace("\u200b", "")
        if len(text) > MAX_TEXT_CHARS:
            raise DocumentError("This filing contains too much text to import.")
        if not re.search(r"[^\W_]", text):
            raise DocumentError("The SEC filing contains no readable text.")
        return list(chunks_from_text(text))


class FilingHTML(HTMLParser):
    """Keep visible prose, inline XBRL values, and table cell boundaries."""

    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    BLOCKS = {"address", "article", "blockquote", "br", "div", "h1", "h2", "h3", "h4",
              "h5", "h6", "li", "p", "section", "table", "tr"}
    HIDDEN = {"head", "script", "style", "template", "ix:header", "ix:hidden", "ix:references", "ix:resources"}
    HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\b", re.IGNORECASE)

    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if self.ignored or tag in self.HIDDEN or "hidden" in attrs or self.HIDDEN_STYLE.search(attrs.get("style") or ""):
            if tag not in self.VOID:
                self.ignored.append(tag)
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if self.ignored:
            for index in range(len(self.ignored) - 1, -1, -1):
                if self.ignored[index] == tag:
                    del self.ignored[index:]
                    break
        elif tag in {"td", "th"}:
            if self.parts and self.parts[-1] != " | ":
                self.parts.append(" | ")
        elif tag in self.BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)
