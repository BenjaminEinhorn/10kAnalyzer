"use strict";

const byId = (id) => document.getElementById(id);
const searchForm = byId("search-form");
const scope = byId("scope");
const question = byId("question");
const results = byId("results");
const uploadDialog = byId("upload-dialog");
const removeDialog = byId("remove-dialog");
const fileInput = byId("file-input");
const uploadButton = byId("upload-button");
const sampleButton = byId("load-sample");
let documents = [];
let selectedFiles = [];
let documentToRemove = null;
let searching = false;
let searchVersion = 0;
let edgarContactConfigured = false;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const node = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  node.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  node.append(use);
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof payload.detail === "string" ? payload.detail : "Something went wrong. Try again.");
    error.status = response.status;
    throw error;
  }
  return payload;
}

function message(target, text, error = false) {
  target.hidden = !text;
  target.textContent = text;
  target.dataset.error = String(error);
}

function secLink(url, label) {
  if (!url || !url.startsWith("https://www.sec.gov/Archives/edgar/data/")) return null;
  const link = element("a", "text-link", label);
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  return link;
}

function renderDocuments(target, entries, allowRemove) {
  target.replaceChildren();
  if (!entries.length) {
    const empty = element("div", "empty-documents");
    empty.append(icon("doc"), element("span", "", "No documents yet. Add a filing to get started."));
    target.append(empty);
    return;
  }
  for (const document of entries) {
    const row = element("div", "document-row");
    const tile = element("div", "tile");
    tile.append(icon("doc"));
    const name = element("div", "document-name");
    const detail = document.passages + (document.passages === 1 ? " passage" : " passages");
    const origin = document.is_sample ? "Fictional sample · " : document.source_url ? "SEC EDGAR · " : "";
    name.append(element("strong", "", document.name), element("small", "", origin + detail));
    const original = allowRemove && secLink(document.source_url, "SEC filing");
    if (original) name.append(original);
    const search = element("button", "text-link", "Search");
    search.type = "button";
    search.setAttribute("aria-label", "Search " + document.name);
    search.addEventListener("click", () => {
      window.location.hash = "search";
      renderView();
      scope.value = String(document.id);
      question.focus();
    });
    row.append(tile, name, search);
    if (allowRemove) {
      const remove = element("button", "icon-button");
      remove.type = "button";
      remove.setAttribute("aria-label", "Remove " + document.name);
      remove.append(icon("trash"));
      remove.addEventListener("click", () => {
        documentToRemove = document;
        byId("remove-description").textContent = document.name + " will be removed from this workspace.";
        message(byId("remove-feedback"), "");
        removeDialog.showModal();
      });
      row.append(remove);
    }
    target.append(row);
  }
}

async function refreshLibrary() {
  const data = await api("/api/library");
  documents = data.documents;
  edgarContactConfigured = data.edgar_contact_configured;
  byId("edgar-contact-field").hidden = edgarContactConfigured;
  byId("edgar-contact").disabled = edgarContactConfigured;
  const previous = scope.value;
  scope.replaceChildren(new Option("All documents", ""));
  for (const document of documents) scope.add(new Option(document.name, document.id));
  if (documents.some((document) => String(document.id) === previous)) scope.value = previous;
  byId("ai-option").hidden = !data.ai_available;
  byId("nav-count").hidden = !documents.length;
  byId("nav-count").textContent = documents.length;
  renderDocuments(byId("recent-documents"), documents.slice(0, 3), false);
  renderDocuments(byId("all-documents"), documents, true);
  const loaded = documents.some((document) => document.is_sample);
  sampleButton.textContent = loaded ? "Search sample filing" : "Load sample filing";
  sampleButton.append(icon("arrow"));
  importedEdgarUrls = new Set(documents.map((document) => document.source_url).filter(Boolean));
  renderEdgarFilings();
}

function renderView() {
  const views = { workspace: "SEC filings", search: "Ask your filings", library: "Document library" };
  const hash = window.location.hash.slice(1);
  const view = Object.hasOwn(views, hash) ? hash : "workspace";
  for (const id of Object.keys(views)) byId(id).hidden = id !== view;
  byId("section-title").textContent = views[view];
  for (const link of document.querySelectorAll("nav [data-view]")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

function resultHeading(title, mode) {
  const heading = element("div", "results-heading");
  const label = element("h2", "", title);
  label.id = "results-title";
  heading.append(label);
  if (mode) heading.append(element("span", "mode", mode));
  results.replaceChildren(heading);
  results.hidden = false;
}

function citation(number) {
  const button = element("button", "citation", "[" + number + "]");
  button.type = "button";
  button.setAttribute("aria-label", "Read source " + number);
  button.addEventListener("click", () => {
    const detail = byId("source-" + number);
    detail.open = true;
    detail.querySelector("summary").focus();
    detail.scrollIntoView({ block: "nearest" });
  });
  return button;
}

function renderResults(data) {
  const mode = { hybrid: "Hybrid search", keyword: "Keyword search" }[data.mode];
  resultHeading(data.answer ? "Answer" : "Search results", mode);
  if (data.mode === "keyword") {
    results.append(element("p", "result-note", "Search by meaning is temporarily unavailable. These results use keywords."));
  }
  if (data.notice) results.append(element("p", "result-note", data.notice));
  if (!data.sources.length) {
    const note = data.mode === "empty"
      ? "Add a document or load the sample filing to search."
      : "No matching passages found. Try a company name, financial term, or figure.";
    results.append(element("p", "result-note", note));
    return;
  }
  if (data.answer) {
    const answer = element("p", "answer");
    for (const fragment of data.answer.split(/(\[\d+\])/)) {
      const match = fragment.match(/^\[(\d+)\]$/);
      const number = match ? Number(match[1]) : 0;
      answer.append(number >= 1 && number <= data.sources.length ? citation(number) : fragment);
    }
    results.append(answer);
  } else {
    data.excerpts.forEach((excerpt, index) => {
      const paragraph = element("p", "excerpt", excerpt);
      paragraph.append(citation(index + 1));
      results.append(paragraph);
    });
  }
  results.append(element("h3", "source-heading", "Source passages"));
  data.sources.forEach((source, index) => {
    const detail = element("details", "source");
    detail.id = "source-" + (index + 1);
    const position = source.page ? "Page " + source.page : "Passage " + source.position;
    const label = "[" + (index + 1) + "] " + source.name + " · " + position;
    detail.append(element("summary", "", label), element("p", "", source.content));
    const original = secLink(source.source_url, "Read the original SEC filing");
    if (original) {
      original.classList.add("source-link");
      detail.append(original);
    }
    results.append(detail);
  });
}

searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (searching) return;
  if (question.value.trim().length < 2) {
    question.setCustomValidity("Enter at least two characters.");
    question.reportValidity();
    return;
  }
  searching = true;
  const version = ++searchVersion;
  const button = byId("search-button");
  button.disabled = true;
  button.textContent = "Searching…";
  resultHeading("Searching your filings");
  results.setAttribute("aria-busy", "true");
  const loading = setTimeout(() => {
    results.append(element("p", "result-note", "The first search may take a little longer while the search model prepares your documents."));
  }, 1400);
  try {
    const data = await api("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: question.value.trim(),
        document_id: scope.value ? Number(scope.value) : null,
        generate_answer: byId("include-ai").checked,
      }),
    });
    if (version === searchVersion) renderResults(data);
  } catch (error) {
    if (version === searchVersion) {
      resultHeading("Search unavailable");
      results.append(element("p", "result-note", error.message));
    }
  } finally {
    clearTimeout(loading);
    searching = false;
    button.disabled = false;
    button.textContent = "Search";
    button.append(icon("arrow"));
    results.removeAttribute("aria-busy");
    if (version === searchVersion && !byId("search").hidden) results.focus();
  }
});

question.addEventListener("input", () => question.setCustomValidity(""));
for (const button of document.querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.question;
    question.setCustomValidity("");
    question.focus();
    if (documents.length) searchForm.requestSubmit();
  });
}

sampleButton.addEventListener("click", async () => {
  const activity = byId("activity");
  sampleButton.disabled = true;
  try {
    const loaded = documents.find((document) => document.is_sample);
    const sample = loaded || await api("/api/sample", { method: "POST" });
    await refreshLibrary();
    scope.value = String(sample.id);
    question.value = "What drove revenue growth in 2024?";
    question.setCustomValidity("");
    question.focus();
    if (!loaded) message(activity, "Sample filing added. You can search it now.");
    else searchForm.requestSubmit();
  } catch (error) {
    message(activity, error.message, true);
  } finally {
    sampleButton.disabled = false;
  }
});

function setFiles(files) {
  selectedFiles = Array.from(files);
  uploadButton.textContent = "Add files";
  uploadButton.disabled = !selectedFiles.length;
  byId("file-list").replaceChildren(...selectedFiles.map((file) => element("li", "", file.name)));
  message(byId("upload-feedback"), "");
}

for (const button of document.querySelectorAll(".add-documents")) {
  button.addEventListener("click", () => {
    fileInput.value = "";
    setFiles([]);
    uploadDialog.showModal();
  });
}
for (const button of document.querySelectorAll(".close-dialog")) {
  button.addEventListener("click", () => {
    const dialog = button.closest("dialog");
    if (!dialog.hasAttribute("aria-busy")) dialog.close();
  });
}
for (const dialog of [uploadDialog, removeDialog]) {
  dialog.addEventListener("cancel", (event) => {
    if (dialog.hasAttribute("aria-busy")) event.preventDefault();
  });
}
fileInput.addEventListener("change", () => setFiles(fileInput.files));
const dropzone = byId("dropzone");
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  if (!fileInput.disabled) {
    fileInput.value = "";
    setFiles(event.dataTransfer.files);
  }
});

byId("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!selectedFiles.length || uploadButton.disabled) return;
  const feedback = byId("upload-feedback");
  if (selectedFiles.length > 20) {
    message(feedback, "Choose up to 20 files at a time.", true);
    return;
  }
  const oversized = selectedFiles.find((file) => file.size > 25 * 1024 * 1024);
  if (oversized) {
    message(feedback, oversized.name + " is larger than 25 MB.", true);
    return;
  }
  const body = new FormData();
  for (const file of selectedFiles) body.append("files", file);
  uploadButton.disabled = true;
  fileInput.disabled = true;
  uploadDialog.setAttribute("aria-busy", "true");
  uploadButton.textContent = "Adding…";
  message(feedback, "Reading your documents…");
  try {
    const data = await api("/api/documents", { method: "POST", body });
    await refreshLibrary();
    const added = data.results.filter((result) => result.status === "added").length;
    const failed = data.results.filter((result) => result.status === "error");
    const duplicates = data.results.length - added - failed.length;
    const summary = [
      added ? added + (added === 1 ? " document added." : " documents added.") : "",
      duplicates ? duplicates + (duplicates === 1 ? " file was already in your library." : " files were already in your library.") : "",
    ].filter(Boolean).join(" ");
    setFiles([]);
    fileInput.value = "";
    if (failed.length) {
      message(feedback, [summary, ...failed.map((file) => file.name + " — " + file.message)].filter(Boolean).join("\n"), true);
    } else {
      uploadDialog.close();
      message(byId("activity"), summary);
    }
  } catch (error) {
    message(feedback, error.message, true);
  } finally {
    uploadDialog.removeAttribute("aria-busy");
    fileInput.disabled = false;
    uploadButton.disabled = !selectedFiles.length;
    uploadButton.textContent = "Add files";
  }
});

byId("remove-button").addEventListener("click", async () => {
  if (!documentToRemove) return;
  const button = byId("remove-button");
  button.disabled = true;
  removeDialog.setAttribute("aria-busy", "true");
  try {
    await api("/api/documents/" + documentToRemove.id, { method: "DELETE" });
    searchVersion += 1;
    results.hidden = true;
    results.replaceChildren();
    await refreshLibrary();
    removeDialog.close();
    message(byId("activity"), "Document removed.");
    documentToRemove = null;
  } catch (error) {
    message(byId("remove-feedback"), error.message, true);
  } finally {
    removeDialog.removeAttribute("aria-busy");
    button.disabled = false;
  }
});

const edgarLookupFeedback = byId("edgar-lookup-feedback");
const edgarImportFeedback = byId("edgar-import-feedback");
const edgarContact = byId("edgar-contact");
const edgarQuery = byId("edgar-query");
const edgarFilter = byId("edgar-form-filter");
const edgarCompanyFilter = byId("edgar-company-filter");
const edgarSelectVisible = byId("edgar-select-visible");
const edgarImport = byId("edgar-import");
const edgarCompanies = new Map();
const edgarSelection = new Map();
const formsByCategory = {
  annual: new Set(["10-K", "20-F", "40-F"]),
  quarterly: new Set(["10-Q"]),
  current: new Set(["8-K", "6-K"]),
};
let importedEdgarUrls = new Set();
let visibleFilings = [];
let edgarLimit = 20;

function edgarRequest(path, method = "GET") {
  const headers = edgarContactConfigured ? {} : { "X-EDGAR-Contact": edgarContact.value.trim() };
  return api("/api/edgar/" + path, { method, headers });
}

async function runEdgarTask(feedback, pending, task) {
  const controls = [byId("edgar-lookup-controls"), byId("edgar-filing-controls")];
  if (controls.some((control) => control.disabled)) return;
  for (const control of controls) control.disabled = true;
  message(feedback, pending);
  try {
    const status = await task();
    message(feedback, status?.text || "", status?.error || false);
  } catch (error) {
    message(feedback, error.message, true);
  } finally {
    for (const control of controls) control.disabled = false;
  }
}

function updateEdgarSelection() {
  const selectable = visibleFilings.filter((filing) => !importedEdgarUrls.has(filing.source_url));
  const visibleSelected = selectable.filter((filing) => edgarSelection.has(filing.key)).length;
  edgarSelectVisible.disabled = !selectable.length;
  edgarSelectVisible.checked = selectable.length > 0 && visibleSelected === selectable.length;
  edgarSelectVisible.indeterminate = visibleSelected > 0 && visibleSelected < selectable.length;
  for (const input of byId("edgar-filing-list").querySelectorAll("input[data-key]")) {
    input.checked = !input.disabled && edgarSelection.has(input.dataset.key);
  }
  const count = edgarSelection.size;
  byId("edgar-selection-count").textContent = count + " selected";
  byId("edgar-clear").hidden = !count;
  edgarImport.disabled = !count;
}

function renderEdgarFilings() {
  for (const [key, filing] of edgarSelection) {
    if (importedEdgarUrls.has(filing.source_url)) edgarSelection.delete(key);
  }

  const category = formsByCategory[edgarFilter.value];
  const filings = [...edgarCompanies.values()]
    .filter((company) => !edgarCompanyFilter.value || String(company.cik) === edgarCompanyFilter.value)
    .flatMap((company) => company.filings)
    .filter((filing) => !category || category.has(filing.form.replace(/\/A$/, "")))
    .sort((first, second) => second.filed.localeCompare(first.filed) || first.company.localeCompare(second.company));
  visibleFilings = filings.slice(0, edgarLimit);

  const list = byId("edgar-filing-list");
  list.replaceChildren();
  for (const filing of visibleFilings) {
    const row = element("tr");
    const importChoice = element("td");
    const checkbox = element("input");
    const imported = importedEdgarUrls.has(filing.source_url);
    checkbox.type = "checkbox";
    checkbox.dataset.key = filing.key;
    checkbox.disabled = imported;
    checkbox.setAttribute("aria-label", "Select " + filing.company + " " + filing.form + " filed " + filing.filed);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) edgarSelection.set(filing.key, filing);
      else edgarSelection.delete(filing.key);
      updateEdgarSelection();
    });
    importChoice.append(checkbox);
    const company = element("td", "edgar-table-company");
    company.append(element("strong", "", filing.company));
    if (filing.ticker) company.append(element("small", "", filing.ticker));
    const form = element("td");
    form.append(element("span", "edgar-form-tag", filing.form));
    const date = element("td", "edgar-filed", filing.filed);
    const source = element("td");
    const original = secLink(filing.source_url, "SEC filing");
    if (original) source.append(original);
    if (imported) source.append(element("small", "edgar-imported", "In library"));
    row.append(importChoice, company, form, date, source);
    list.append(row);
  }

  const hasCompanies = edgarCompanies.size > 0;
  byId("edgar-filters").hidden = !hasCompanies;
  byId("edgar-table-wrap").hidden = !filings.length;
  const empty = byId("edgar-empty");
  empty.hidden = filings.length > 0;
  empty.textContent = hasCompanies ? "No recent filings match these filters." : "Add a company above to see its filings here.";
  const count = byId("edgar-filings-count");
  count.hidden = !hasCompanies;
  count.textContent = visibleFilings.length + " of " + filings.length + " filings";
  byId("edgar-selection-bar").hidden = !hasCompanies;
  byId("edgar-more").hidden = filings.length <= edgarLimit;
  updateEdgarSelection();
}

function renderEdgarCompanies() {
  const tracked = byId("edgar-tracked");
  const previousCompany = edgarCompanyFilter.value;
  tracked.replaceChildren();
  edgarCompanyFilter.replaceChildren(new Option("All companies", ""));
  for (const company of edgarCompanies.values()) {
    edgarCompanyFilter.add(new Option(company.name, company.cik));
    const chip = element("li", "edgar-tracked-company");
    const remove = element("button", "icon-button");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove " + company.name + " from view");
    remove.append(icon("close"));
    remove.addEventListener("click", () => {
      edgarCompanies.delete(company.cik);
      for (const filing of company.filings) edgarSelection.delete(filing.key);
      renderEdgarCompanies();
      renderEdgarFilings();
      edgarQuery.focus();
    });
    chip.append(element("span", "", company.ticker || company.name), remove);
    tracked.append(chip);
  }
  if (edgarCompanies.has(Number(previousCompany))) edgarCompanyFilter.value = previousCompany;
  byId("edgar-coverage").hidden = !edgarCompanies.size;
}

async function addEdgarCompany(company) {
  if (edgarCompanies.has(company.cik)) return { text: company.name + " is already in view." };
  const result = await edgarRequest("companies/" + company.cik + "/filings");
  const filings = result.filings.map((filing) => ({
    ...filing,
    company: result.name,
    cik: company.cik,
    ticker: company.ticker,
    key: company.cik + ":" + filing.accession,
  }));
  edgarCompanies.set(company.cik, { ...company, name: result.name, filings });
  byId("edgar-companies").hidden = true;
  renderEdgarCompanies();
  edgarCompanyFilter.value = "";
  edgarLimit = 20;
  renderEdgarFilings();
  edgarQuery.value = "";
  byId("edgar-filings-title").focus();
  const text = filings.length ? result.name + " added to the filing list." : "No supported recent filings found for " + result.name + ".";
  return { text };
}

function renderEdgarMatches(companies) {
  const list = byId("edgar-companies");
  list.hidden = false;
  for (const company of companies) {
    const row = element("div", "edgar-match");
    const label = element("div");
    const detail = (company.ticker ? company.ticker + " · " : "") + "CIK " + company.cik;
    label.append(element("strong", "", company.name), element("small", "", detail));
    const inView = edgarCompanies.has(company.cik);
    const add = element("button", "button secondary", inView ? "In view" : "Add company");
    add.type = "button";
    add.disabled = inView;
    add.setAttribute("aria-label", (inView ? "In view, " : "Add ") + company.name + " (" + detail + ")");
    add.addEventListener("click", () => runEdgarTask(edgarLookupFeedback, "Loading recent filings…", () => addEdgarCompany(company)));
    row.append(label, add);
    list.append(row);
  }
}

byId("edgar-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = edgarQuery.value.trim();
  if (!query) {
    message(edgarLookupFeedback, "Enter a company name, ticker, or CIK.", true);
    return;
  }
  runEdgarTask(edgarLookupFeedback, "Looking up companies on EDGAR…", async () => {
    const list = byId("edgar-companies");
    list.hidden = true;
    list.replaceChildren();
    const { companies } = await edgarRequest("companies?" + new URLSearchParams({ q: query }));
    if (!companies.length) return { text: "No companies found. Try a ticker or SEC CIK." };
    const ticker = query.toUpperCase().replaceAll(".", "-");
    const exact = companies.find((company) => company.ticker.toUpperCase() === ticker);
    if (exact || companies.length === 1) return addEdgarCompany(exact || companies[0]);
    renderEdgarMatches(companies);
    return { text: "Choose a company to add its filings." };
  });
});

for (const control of [edgarFilter, edgarCompanyFilter]) {
  control.addEventListener("change", () => {
    edgarLimit = 20;
    renderEdgarFilings();
  });
}
edgarSelectVisible.addEventListener("change", () => {
  for (const filing of visibleFilings) {
    if (importedEdgarUrls.has(filing.source_url)) continue;
    if (edgarSelectVisible.checked) edgarSelection.set(filing.key, filing);
    else edgarSelection.delete(filing.key);
  }
  updateEdgarSelection();
});
byId("edgar-clear").addEventListener("click", () => {
  edgarSelection.clear();
  updateEdgarSelection();
  edgarSelectVisible.focus();
});
byId("edgar-more").addEventListener("click", () => {
  edgarLimit += 20;
  renderEdgarFilings();
});

edgarImport.addEventListener("click", () => {
  if (!edgarSelection.size) return;
  if (!edgarContactConfigured && !edgarContact.reportValidity()) return;
  runEdgarTask(edgarImportFeedback, "Preparing import…", async () => {
    const queue = [...edgarSelection.values()];
    let added = 0;
    let duplicates = 0;
    const errors = [];
    for (const [index, filing] of queue.entries()) {
      message(edgarImportFeedback, "Importing filing " + (index + 1) + " of " + queue.length + "…");
      try {
        const imported = await edgarRequest("companies/" + filing.cik + "/filings/" + filing.accession + "/import", "POST");
        if (imported.added) added += 1;
        else duplicates += 1;
        edgarSelection.delete(filing.key);
        importedEdgarUrls.add(filing.source_url);
      } catch (error) {
        errors.push(filing.company + " · " + filing.form + " · " + filing.filed + " — " + error.message);
        if (error.status === 503 || error.status === 502) break;
      }
    }
    if (added || duplicates) {
      byId("edgar-search-imports").hidden = false;
      try {
        await refreshLibrary();
      } catch (error) {
        errors.push("Could not refresh the library. Reload the page to see the latest imports.");
      }
    }
    renderEdgarFilings();
    const summary = [
      added ? added + (added === 1 ? " filing imported." : " filings imported.") : "",
      duplicates ? duplicates + (duplicates === 1 ? " filing already in library." : " filings already in library.") : "",
      ...errors,
      edgarSelection.size ? edgarSelection.size + " still selected for retry." : "",
    ].filter(Boolean).join("\n");
    return { text: summary, error: Boolean(errors.length) };
  });
});

window.addEventListener("hashchange", renderView);
renderView();
refreshLibrary().catch((error) => message(byId("activity"), error.message, true));
