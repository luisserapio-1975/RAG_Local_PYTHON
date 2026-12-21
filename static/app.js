(() => {
  "use strict";

  const STORAGE_KEY_HISTORY = "rag_local_history_v1";
  const STORAGE_KEY_MODEL = "rag_local_model_v1";
  const STORAGE_KEY_THEME = "rag_local_theme_v1";

  const state = {
    models: [],
    ollamaOnline: false,
    documents: [],
    selectedDocs: new Set(),
    history: [], // [{id, question, answer, thinking, model, sources, stats, timestamp}]
    streamingController: null,
  };

  // Elementos DOM
  const el = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    btnOpenSidebar: document.getElementById("btn-open-sidebar"),
    btnCloseSidebar: document.getElementById("btn-close-sidebar"),
    ollamaStatusPill: document.getElementById("ollama-status-pill"),
    ollamaStatusText: document.getElementById("ollama-status-text"),
    modelSelect: document.getElementById("model-select"),
    modelMeta: document.getElementById("model-meta"),
    btnRefreshModels: document.getElementById("btn-refresh-models"),
    topkRange: document.getElementById("topk-range"),
    topkValue: document.getElementById("topk-value"),
    tempRange: document.getElementById("temp-range"),
    tempValue: document.getElementById("temp-value"),
    docsCounter: document.getElementById("docs-counter"),
    indexSummary: document.getElementById("index-summary"),
    docsList: document.getElementById("docs-list"),
    btnSelectAll: document.getElementById("btn-select-all"),
    btnSelectNone: document.getElementById("btn-select-none"),
    btnReindex: document.getElementById("btn-reindex"),
    btnUpload: document.getElementById("btn-upload"),
    fileUpload: document.getElementById("file-upload"),
    exportIncludeSources: document.getElementById("export-include-sources"),
    btnExportAll: document.getElementById("btn-export-all"),
    btnExportLast: document.getElementById("btn-export-last"),
    btnClearChat: document.getElementById("btn-clear-chat"),
    activeModelBadge: document.getElementById("active-model-badge"),
    activeDocsBadge: document.getElementById("active-docs-badge"),
    activeChunksBadge: document.getElementById("active-chunks-badge"),
    activeSourceBadge: document.getElementById("active-source-badge"),
    searchStatus: document.getElementById("search-status"),
    btnTheme: document.getElementById("btn-theme"),
    iconMoon: document.getElementById("icon-moon"),
    iconSun: document.getElementById("icon-sun"),
    chatScroll: document.getElementById("chat-scroll"),
    welcomeScreen: document.getElementById("welcome-screen"),
    messagesList: document.getElementById("messages-list"),
    askForm: document.getElementById("ask-form"),
    questionInput: document.getElementById("question-input"),
    btnSend: document.getElementById("btn-send"),
    btnStop: document.getElementById("btn-stop"),
    toast: document.getElementById("toast"),
  };

  let toastTimer = null;
  function showToast(message) {
    el.toast.textContent = message;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.hidden = true;
    }, 3200);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInlineMarkdown(text) {
    let html = escapeHtml(text);
    // Código inline
    html = html.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
    // Negrito
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Itálico simples
    html = html.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
    // Destaque para citações [Fonte N]
    html = html.replace(/\[Fonte\s+(\d+)\]/gi, '<span class="cite-chip">Fonte $1</span>');
    return html;
  }

  function renderMarkdown(rawText) {
    if (!rawText) return "";
    const text = String(rawText).replace(/\r\n/g, "\n");
    const segments = [];
    const fenceRegex = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
    let lastIndex = 0;
    let match;

    while ((match = fenceRegex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        segments.push({ type: "text", content: text.slice(lastIndex, match.index) });
      }
      segments.push({ type: "code", lang: match[1] || "texto", content: match[2] });
      lastIndex = fenceRegex.lastIndex;
    }
    if (lastIndex < text.length) {
      segments.push({ type: "text", content: text.slice(lastIndex) });
    }

    const out = [];
    for (const seg of segments) {
      if (seg.type === "code") {
        const lang = escapeHtml(seg.lang);
        const code = escapeHtml(seg.content.replace(/\n$/, ""));
        out.push(
          `<div class="code-block">` +
            `<div class="code-block-head"><span>${lang}</span>` +
            `<button type="button" class="copy-code-btn">Copiar</button></div>` +
            `<pre><code>${code}</code></pre>` +
          `</div>`
        );
        continue;
      }

      const lines = seg.content.split("\n");
      let i = 0;
      while (i < lines.length) {
        const line = lines[i];
        if (!line.trim()) {
          i++;
          continue;
        }
        // Headings
        const hMatch = line.match(/^(#{1,4})\s+(.*)$/);
        if (hMatch) {
          const level = hMatch[1].length;
          out.push(`<h${level}>${formatInlineMarkdown(hMatch[2])}</h${level}>`);
          i++;
          continue;
        }
        // Blockquote
        if (line.trimStart().startsWith("> ")) {
          const quoteLines = [];
          while (i < lines.length && lines[i].trimStart().startsWith("> ")) {
            quoteLines.push(lines[i].trimStart().slice(2));
            i++;
          }
          out.push(`<blockquote>${formatInlineMarkdown(quoteLines.join(" "))}</blockquote>`);
          continue;
        }
        // Unordered list
        if (/^\s*[-*•]\s+/.test(line)) {
          const items = [];
          while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
            items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*[-*•]\s+/, ""))}</li>`);
            i++;
          }
          out.push(`<ul>${items.join("")}</ul>`);
          continue;
        }
        // Ordered list
        if (/^\s*\d+\.\s+/.test(line)) {
          const items = [];
          while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
            items.push(`<li>${formatInlineMarkdown(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
            i++;
          }
          out.push(`<ol>${items.join("")}</ol>`);
          continue;
        }
        // Paragraph
        const paraLines = [];
        while (
          i < lines.length &&
          lines[i].trim() &&
          !/^(#{1,4})\s+/.test(lines[i]) &&
          !lines[i].trimStart().startsWith("> ") &&
          !/^\s*[-*•]\s+/.test(lines[i]) &&
          !/^\s*\d+\.\s+/.test(lines[i])
        ) {
          paraLines.push(formatInlineMarkdown(lines[i]));
          i++;
        }
        out.push(`<p>${paraLines.join("<br>")}</p>`);
      }
    }
    return out.join("");
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  // Tema
  function applyTheme(theme) {
    const isDark = theme === "dark";
    document.documentElement.setAttribute("data-theme", isDark ? "dark" : "light");
    el.iconMoon.hidden = isDark;
    el.iconSun.hidden = !isDark;
    localStorage.setItem(STORAGE_KEY_THEME, isDark ? "dark" : "light");
  }

  // Persistência local do histórico
  function saveHistory() {
    try {
      localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(state.history.slice(-30)));
    } catch {
      // ignora erro de quota
    }
    updateExportButtons();
  }

  function loadHistory() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY_HISTORY) || "[]");
      if (Array.isArray(raw)) {
        state.history = raw;
      }
    } catch {
      state.history = [];
    }
  }

  function updateExportButtons() {
    const hasCompleted = state.history.some((item) => item.answer && item.answer.trim());
    el.btnExportAll.disabled = !hasCompleted;
    el.btnExportLast.disabled = !hasCompleted;
    el.btnClearChat.disabled = state.history.length === 0;
  }

  function updateTopBadges() {
    const model = el.modelSelect.value;
    el.activeModelBadge.textContent = `Modelo IA : ${model || "Sem modelo"}`;
    const active = state.selectedDocs.size;
    const total = state.documents.length;
    el.activeDocsBadge.textContent =
      total === 0 ? "0 docs" : active === total ? `${total} docs ativos` : `${active}/${total} docs ativos`;
  }

  function updateMostRelevantSource(sources) {
    const mostRelevant = Array.isArray(sources) && sources.length
      ? sources.reduce((best, source) => Number(source.score ?? 0) > Number(best.score ?? 0) ? source : best)
      : null;
    const sourceName = mostRelevant?.doc_name || "—";
    const score = mostRelevant?.score != null ? ` (${mostRelevant.score}%)` : "";
    const label = `Fonte mais relevante: ${sourceName}${score}`;
    el.activeSourceBadge.textContent = label;
    el.activeSourceBadge.title = label;
  }

  function renderModelMeta() {
    const name = el.modelSelect.value;
    const m = state.models.find((item) => item.name === name);
    if (!m) {
      el.modelMeta.textContent = state.ollamaOnline
        ? "Nenhum modelo instalado no Ollama."
        : "Inicia o Ollama para listar os modelos.";
      updateTopBadges();
      return;
    }
    const parts = [];
    if (m.parameter_size) parts.push(m.parameter_size);
    if (m.size_label) parts.push(m.size_label);
    if (m.quantization) parts.push(m.quantization);
    el.modelMeta.textContent = parts.join(" · ");
    localStorage.setItem(STORAGE_KEY_MODEL, name);
    updateTopBadges();
  }

  function renderModels(ollama) {
    state.ollamaOnline = Boolean(ollama.online);
    state.models = Array.isArray(ollama.models) ? ollama.models : [];

    el.ollamaStatusPill.className = "status-pill " + (state.ollamaOnline ? "status-online" : "status-offline");
    el.ollamaStatusText.textContent = state.ollamaOnline
      ? `Ollama online (${state.models.length} modelos)`
      : "Ollama desligado";

    const saved = localStorage.getItem(STORAGE_KEY_MODEL);
    const prev = el.modelSelect.value;
    el.modelSelect.innerHTML = "";

    if (!state.models.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = state.ollamaOnline ? "Sem modelos instalados" : "Sem ligação ao Ollama";
      el.modelSelect.appendChild(opt);
      el.modelSelect.disabled = true;
    } else {
      el.modelSelect.disabled = false;
      for (const m of state.models) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = m.size_label ? `${m.name} (${m.size_label})` : m.name;
        el.modelSelect.appendChild(opt);
      }
      const preferred = [prev, saved].find((v) => v && state.models.some((m) => m.name === v));
      if (preferred) {
        el.modelSelect.value = preferred;
      }
    }

    if (ollama.error && !state.ollamaOnline) {
      el.modelMeta.textContent = ollama.error;
    } else {
      renderModelMeta();
    }
    updateTopBadges();
  }

  function renderDocuments(indexData) {
    const docs = Array.isArray(indexData.documents) ? indexData.documents : [];
    const hadDocs = state.documents.length > 0;
    const prevSelected = new Set(state.selectedDocs);
    state.documents = docs;
    el.activeChunksBadge.textContent = `${indexData.total_chunks || 0} chunks carregadas`;

    // Por omissão seleciona todos; mantém escolhas anteriores quando atualiza
    const nextSelected = new Set();
    for (const d of docs) {
      if (!hadDocs || prevSelected.has(d.name)) {
        nextSelected.add(d.name);
      }
    }
    if (nextSelected.size === 0 && docs.length > 0 && !hadDocs) {
      docs.forEach((d) => nextSelected.add(d.name));
    }
    state.selectedDocs = nextSelected;

    el.docsCounter.textContent = String(docs.length);
    const pagesPart = indexData.total_pages ? `${indexData.total_pages} págs · ` : "";
    el.indexSummary.textContent =
      docs.length > 0
        ? `${pagesPart}${indexData.total_chunks} fragmentos indexados`
        : "Coloca ficheiros (.pdf, .txt, .md, .docx, .csv, .json) na pasta docs/.";

    el.docsList.innerHTML = "";
    if (!docs.length) {
      const empty = document.createElement("div");
      empty.className = "docs-empty";
      empty.textContent = "A pasta docs/ está vazia.";
      el.docsList.appendChild(empty);
      updateTopBadges();
      return;
    }

    for (const doc of docs) {
      const label = document.createElement("label");
      label.className = "doc-item";

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.selectedDocs.has(doc.name);
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedDocs.add(doc.name);
        else state.selectedDocs.delete(doc.name);
        updateTopBadges();
      });

      const info = document.createElement("div");
      info.className = "doc-info";

      const nameDiv = document.createElement("div");
      nameDiv.className = "doc-name";
      nameDiv.textContent = doc.name;
      nameDiv.title = doc.name;

      const metaParts = [formatBytes(doc.size_bytes)];
      if (doc.pages) metaParts.push(`${doc.pages} págs`);
      metaParts.push(`${doc.chunks} chunks`);
      const metaDiv = document.createElement("div");
      metaDiv.className = "doc-meta";
      metaDiv.textContent = metaParts.join(" · ");

      info.appendChild(nameDiv);
      info.appendChild(metaDiv);

      if (Array.isArray(doc.warnings) && doc.warnings.length) {
        const warnDiv = document.createElement("div");
        warnDiv.className = "doc-warn";
        warnDiv.textContent = doc.warnings[0];
        info.appendChild(warnDiv);
      }

      label.appendChild(cb);
      label.appendChild(info);
      el.docsList.appendChild(label);
    }

    updateTopBadges();
  }

  function renderStatsLine(entry) {
    const parts = [];
    const s = entry.stats || {};
    if (s.elapsed_s != null) parts.push(`${s.elapsed_s}s`);
    if (s.tokens_per_sec != null) parts.push(`${s.tokens_per_sec} tok/s`);
    if (s.eval_count) parts.push(`${s.eval_count} tokens`);
    if (entry.timestamp) parts.push(entry.timestamp);
    return parts.join(" · ");
  }

  function buildSourcesHtml(sources) {
    if (!Array.isArray(sources) || !sources.length) return "";
    const items = sources
      .map((src) => {
        const page = src.page ? ` (pág. ${src.page})` : "";
        const label = `[Fonte ${escapeHtml(src.rank)}] ${escapeHtml(src.doc_name)}${escapeHtml(page)}`;
        const score = src.score != null ? `${src.score}%` : "—";
        return (
          `<div class="source-item">` +
            `<div class="source-head">` +
              `<span class="source-title">${label}</span>` +
              `<span class="source-score">relevância ${escapeHtml(score)}</span>` +
            `</div>` +
            `<div class="source-excerpt">${escapeHtml(src.text)}</div>` +
          `</div>`
        );
      })
      .join("");
    return (
      `<details class="details-box sources-box">` +
        `<summary>Fontes consultadas (${sources.length})</summary>` +
        `<div class="sources-list">${items}</div>` +
      `</details>`
    );
  }

  function createExchangeCard(entry) {
    const card = document.createElement("div");
    card.className = "exchange-card";
    card.dataset.id = entry.id;

    const userMsg = document.createElement("div");
    userMsg.className = "msg-user";
    userMsg.textContent = entry.question;

    const assistant = document.createElement("div");
    assistant.className = "msg-assistant";

    const head = document.createElement("div");
    head.className = "assistant-head";

    const meta = document.createElement("div");
    meta.className = "assistant-meta";
    const modelTag = document.createElement("span");
    modelTag.className = "model-tag";
    modelTag.textContent = entry.model || "Ollama";
    const statsSpan = document.createElement("span");
    statsSpan.className = "stats-text";
    statsSpan.textContent = renderStatsLine(entry);
    meta.appendChild(modelTag);
    meta.appendChild(statsSpan);

    const actions = document.createElement("div");
    actions.className = "assistant-actions";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "btn-secondary xs";
    copyBtn.textContent = "Copiar";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(entry.answer || "");
        showToast("Resposta copiada para a área de transferência.");
      } catch {
        showToast("Não foi possível copiar automaticamente.");
      }
    });

    const exportBtn = document.createElement("button");
    exportBtn.type = "button";
    exportBtn.className = "btn-secondary xs";
    exportBtn.textContent = "Exportar .txt";
    exportBtn.disabled = !entry.answer;
    exportBtn.addEventListener("click", () => exportEntries([entry], "single"));

    actions.appendChild(copyBtn);
    actions.appendChild(exportBtn);

    head.appendChild(meta);
    head.appendChild(actions);

    const body = document.createElement("div");
    body.className = "assistant-body";
    if (entry.error) {
      body.innerHTML = `<div class="error-box">${escapeHtml(entry.error)}</div>`;
    } else if (entry.answer) {
      body.innerHTML = renderMarkdown(entry.answer);
    } else {
      body.innerHTML =
        `<div class="typing-indicator">` +
        `<span class="typing-dots"><span></span><span></span><span></span></span>` +
        `<span>A pesquisar em docs/ e a gerar resposta...</span></div>`;
    }

    const thinkingSlot = document.createElement("div");
    thinkingSlot.className = "thinking-slot";
    if (entry.thinking) {
      thinkingSlot.innerHTML =
        `<details class="details-box">` +
          `<summary>Raciocínio do modelo</summary>` +
          `<div class="thinking-content">${escapeHtml(entry.thinking)}</div>` +
        `</details>`;
    }

    const sourcesSlot = document.createElement("div");
    sourcesSlot.className = "sources-slot";
    if (entry.sources && entry.sources.length) {
      sourcesSlot.innerHTML = buildSourcesHtml(entry.sources);
    }

    assistant.appendChild(head);
    assistant.appendChild(thinkingSlot);
    assistant.appendChild(body);
    assistant.appendChild(sourcesSlot);

    card.appendChild(userMsg);
    card.appendChild(assistant);

    return { card, body, statsSpan, exportBtn, thinkingSlot, sourcesSlot };
  }

  function renderAllHistory() {
    el.messagesList.innerHTML = "";
    el.welcomeScreen.hidden = state.history.length > 0;
    for (const entry of state.history) {
      const refs = createExchangeCard(entry);
      el.messagesList.appendChild(refs.card);
    }
    updateExportButtons();
  }

  function scrollToBottom(force = false) {
    const distance = el.chatScroll.scrollHeight - el.chatScroll.scrollTop - el.chatScroll.clientHeight;
    if (force || distance < 140) {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      renderModels(data.ollama || { online: false, models: [] });
      renderDocuments(data.index || { documents: [], total_chunks: 0, total_pages: 0 });
    } catch (err) {
      renderModels({ online: false, models: [], error: `Erro ao ligar ao servidor: ${err.message}` });
    }
  }

  async function refreshModels() {
    el.btnRefreshModels.disabled = true;
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      renderModels(data);
      showToast(data.online ? `${data.models.length} modelo(s) detetado(s) no Ollama.` : "Ollama não está acessível.");
    } catch {
      showToast("Falha ao atualizar a lista de modelos.");
    } finally {
      el.btnRefreshModels.disabled = false;
    }
  }

  async function reindexDocs(force = false) {
    el.btnReindex.disabled = true;
    const oldText = el.btnReindex.textContent;
    el.btnReindex.textContent = "A ler...";
    try {
      const res = await fetch("/api/reindex", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force }),
      });
      const summary = await res.json();
      renderDocuments(summary);
      showToast(`Índice atualizado: ${summary.total_documents} doc(s), ${summary.total_chunks} fragmentos.`);
    } catch (err) {
      showToast(`Erro ao reindexar: ${err.message}`);
    } finally {
      el.btnReindex.disabled = false;
      el.btnReindex.textContent = oldText;
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    el.btnUpload.disabled = true;
    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.error || "Falha ao carregar o ficheiro.");
        return;
      }
      // Garante que o novo documento fica selecionado
      state.selectedDocs.add(data.uploaded);
      renderDocuments(data.index);
      showToast(`"${data.uploaded}" adicionado e indexado!`);
    } catch (err) {
      showToast(`Erro ao enviar ficheiro: ${err.message}`);
    } finally {
      el.btnUpload.disabled = false;
      el.fileUpload.value = "";
    }
  }

  async function exportEntries(entries, mode = "single") {
    const valid = entries.filter((e) => e && e.answer && e.answer.trim());
    if (!valid.length) {
      showToast("Não existem respostas concluídas para exportar.");
      return;
    }
    try {
      const res = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entries: valid,
          mode,
          include_sources: el.exportIncludeSources.checked,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        showToast(err.error || "Erro ao exportar ficheiro TXT.");
        return;
      }
      const filename =
        res.headers.get("X-Export-Filename") ||
        (mode === "all" ? "conversa_rag.txt" : "resposta_rag.txt");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Ficheiro exportado: ${filename}`);
    } catch (err) {
      showToast(`Erro na exportação TXT: ${err.message}`);
    }
  }

  function setStreamingUI(isStreaming) {
    el.btnSend.hidden = isStreaming;
    el.btnStop.hidden = !isStreaming;
    el.questionInput.disabled = isStreaming;
  }

  async function askQuestion(questionText) {
    const question = (questionText || "").trim();
    if (!question || state.streamingController) return;

    const model = el.modelSelect.value;
    if (!model) {
      showToast("Seleciona um modelo Ollama antes de perguntar.");
      return;
    }
    if (state.documents.length > 0 && state.selectedDocs.size === 0) {
      showToast("Seleciona pelo menos um documento em docs/.");
      return;
    }

    el.welcomeScreen.hidden = true;
    const historySnapshot = state.history
      .filter((h) => h.answer && !h.error)
      .slice(-4)
      .map((h) => ({ question: h.question, answer: h.answer }));

    const entry = {
      id: `q_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      question,
      answer: "",
      thinking: "",
      model,
      sources: [],
      stats: {},
      timestamp: new Date().toLocaleString("pt-PT"),
      error: null,
    };

    state.history.push(entry);
    const refs = createExchangeCard(entry);
    el.messagesList.appendChild(refs.card);
    scrollToBottom(true);

    el.questionInput.value = "";
    autoResizeTextarea();

    const controller = new AbortController();
    state.streamingController = controller;
    setStreamingUI(true);
    updateMostRelevantSource([]);
    el.searchStatus.hidden = false;

    let renderScheduled = false;
    const scheduleRender = () => {
      if (renderScheduled) return;
      renderScheduled = true;
      requestAnimationFrame(() => {
        renderScheduled = false;
        refs.body.innerHTML = renderMarkdown(entry.answer);
        if (entry.thinking) {
          let details = refs.thinkingSlot.querySelector("details");
          if (!details) {
            refs.thinkingSlot.innerHTML =
              `<details class="details-box">` +
                `<summary>Raciocínio do modelo</summary>` +
                `<div class="thinking-content"></div>` +
              `</details>`;
            details = refs.thinkingSlot.querySelector("details");
          }
          details.querySelector(".thinking-content").textContent = entry.thinking;
        }
        scrollToBottom(false);
      });
    };

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question,
          model,
          top_k: Number(el.topkRange.value),
          temperature: Number(el.tempRange.value),
          selected_docs: state.documents.length > 0 ? Array.from(state.selectedDocs) : null,
          history: historySnapshot,
        }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({ error: "Erro no servidor." }));
        throw new Error(errData.error || `HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const rawEvent = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");

          let eventName = "message";
          let dataLines = [];
          for (const line of rawEvent.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;

          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          if (eventName === "sources") {
            entry.sources = payload.sources || [];
            refs.sourcesSlot.innerHTML = buildSourcesHtml(entry.sources);
            updateMostRelevantSource(entry.sources);
            el.searchStatus.hidden = true;
            scrollToBottom(false);
          } else if (eventName === "thinking") {
            entry.thinking += payload.text || "";
            scheduleRender();
          } else if (eventName === "token") {
            entry.answer += payload.text || "";
            scheduleRender();
          } else if (eventName === "done") {
            entry.answer = payload.answer || entry.answer;
            entry.thinking = payload.thinking || entry.thinking;
            entry.stats = payload.stats || {};
            entry.timestamp = payload.timestamp || entry.timestamp;
            refs.body.innerHTML = renderMarkdown(entry.answer || "*Sem resposta gerada.*");
            refs.statsSpan.textContent = renderStatsLine(entry);
            refs.exportBtn.disabled = !entry.answer.trim();
            scrollToBottom(false);
          } else if (eventName === "error") {
            entry.error = payload.error || "Erro ao gerar resposta.";
            refs.body.innerHTML = `<div class="error-box">${escapeHtml(entry.error)}</div>`;
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (!entry.answer) {
          entry.error = "Geração interrompida pelo utilizador.";
          refs.body.innerHTML = `<div class="error-box">${escapeHtml(entry.error)}</div>`;
        } else {
          entry.stats.elapsed_s = "interrompido";
          refs.statsSpan.textContent = renderStatsLine(entry);
          refs.exportBtn.disabled = false;
        }
      } else {
        entry.error = err.message || "Erro inesperado na comunicação.";
        refs.body.innerHTML = `<div class="error-box">${escapeHtml(entry.error)}</div>`;
      }
    } finally {
      state.streamingController = null;
      el.searchStatus.hidden = true;
      setStreamingUI(false);
      saveHistory();
      el.questionInput.focus();
    }
  }

  function autoResizeTextarea() {
    el.questionInput.style.height = "auto";
    el.questionInput.style.height = Math.min(el.questionInput.scrollHeight, 160) + "px";
  }

  // Event listeners
  function bindEvents() {
    el.btnTheme.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "dark" ? "light" : "dark");
    });

    el.btnOpenSidebar.addEventListener("click", () => {
      el.sidebar.classList.add("open");
      el.sidebarBackdrop.hidden = false;
    });
    const closeSidebar = () => {
      el.sidebar.classList.remove("open");
      el.sidebarBackdrop.hidden = true;
    };
    el.btnCloseSidebar.addEventListener("click", closeSidebar);
    el.sidebarBackdrop.addEventListener("click", closeSidebar);

    el.modelSelect.addEventListener("change", renderModelMeta);
    el.btnRefreshModels.addEventListener("click", refreshModels);

    el.topkRange.addEventListener("input", () => {
      el.topkValue.textContent = el.topkRange.value;
    });
    el.tempRange.addEventListener("input", () => {
      el.tempValue.textContent = Number(el.tempRange.value).toFixed(2).replace(/0$/, "");
    });

    el.btnSelectAll.addEventListener("click", () => {
      state.documents.forEach((d) => state.selectedDocs.add(d.name));
      el.docsList.querySelectorAll('input[type="checkbox"]').forEach((cb) => (cb.checked = true));
      updateTopBadges();
    });
    el.btnSelectNone.addEventListener("click", () => {
      state.selectedDocs.clear();
      el.docsList.querySelectorAll('input[type="checkbox"]').forEach((cb) => (cb.checked = false));
      updateTopBadges();
    });

    el.btnReindex.addEventListener("click", () => reindexDocs(false));
    el.btnUpload.addEventListener("click", () => el.fileUpload.click());
    el.fileUpload.addEventListener("change", () => uploadFile(el.fileUpload.files[0]));

    el.btnExportAll.addEventListener("click", () => exportEntries(state.history, "all"));
    el.btnExportLast.addEventListener("click", () => {
      const last = [...state.history].reverse().find((h) => h.answer && h.answer.trim());
      if (last) exportEntries([last], "single");
    });
    el.btnClearChat.addEventListener("click", () => {
      if (state.streamingController) state.streamingController.abort();
      state.history = [];
      saveHistory();
      renderAllHistory();
      showToast("Histórico limpo.");
    });

    el.askForm.addEventListener("submit", (e) => {
      e.preventDefault();
      askQuestion(el.questionInput.value);
    });
    el.btnStop.addEventListener("click", () => {
      if (state.streamingController) state.streamingController.abort();
    });

    el.questionInput.addEventListener("input", autoResizeTextarea);
    el.questionInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        askQuestion(el.questionInput.value);
      }
    });

    // Sugestões no ecrã inicial
    document.querySelectorAll(".suggestion-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.dataset.q;
        if (q) askQuestion(q);
      });
    });

    // Delegação para botão "Copiar" em blocos de código
    el.messagesList.addEventListener("click", async (e) => {
      const btn = e.target.closest(".copy-code-btn");
      if (!btn) return;
      const codeEl = btn.closest(".code-block")?.querySelector("pre code");
      if (!codeEl) return;
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Copiado!";
        setTimeout(() => (btn.textContent = "Copiar"), 1500);
      } catch {
        showToast("Não foi possível copiar o código.");
      }
    });
  }

  // Inicialização
  function init() {
    applyTheme(localStorage.getItem(STORAGE_KEY_THEME) || "light");
    loadHistory();
    renderAllHistory();
    bindEvents();
    loadStatus();
  }

  init();
})();
