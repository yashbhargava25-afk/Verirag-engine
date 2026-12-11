function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function traceRagApp() {
  return {
    ready: false,
    workspace: "default",
    sessionId: crypto.randomUUID(),
    authUser: {
      user_id: "demo_engineer",
      role: "editor",
      clearance: "confidential",
    },
    token: "",
    dragActive: false,
    redactPii: true,
    uploadAccessLevel: "internal",
    uploading: false,
    uploadProgress: 0,
    uploadStatusText: "",
    documents: [],
    totalChunks: 0,
    promptInput: "",
    streaming: false,
    messages: [],
    inspectorOpen: false,
    activeSource: null,
    activeSourceList: [],
    metrics: {
      latencyMs: null,
      promptGuard: "passed",
      piiGuard: "ready",
    },
    toast: {
      visible: false,
      message: "",
      type: "info",
    },

    async init() {
      await this.checkReady();
      await this.refreshToken();
      await this.fetchDocuments();
    },

    showToast(message, type = "info") {
      this.toast = { visible: true, message, type };
      setTimeout(() => {
        this.toast.visible = false;
      }, 4000);
    },

    authHeaders() {
      return this.token ? { Authorization: `Bearer ${this.token}` } : {};
    },

    async checkReady() {
      try {
        const res = await fetch("/ready");
        this.ready = res.ok;
      } catch {
        this.ready = false;
      }
    },

    async refreshToken() {
      try {
        const res = await fetch("/api/v1/auth/token", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(this.authUser),
        });
        if (!res.ok) {
          const err = await res.json();
          this.showToast(err.detail || "Unable to issue JWT", "error");
          return;
        }
        const data = await res.json();
        this.token = data.access_token;
        this.showToast(`JWT issued for ${data.user_id} (${data.role}/${data.clearance})`);
        await this.fetchDocuments();
      } catch (err) {
        this.showToast("Failed to contact auth endpoint", "error");
      }
    },

    async fetchDocuments() {
      try {
        const res = await fetch(
          `/api/v1/documents?workspace=${encodeURIComponent(this.workspace)}`,
          { headers: this.authHeaders() }
        );
        if (!res.ok) return;
        const data = await res.json();
        this.documents = data.documents || [];
        this.totalChunks = data.total_chunks || 0;
      } catch {
        // Ignore silent refresh error
      }
    },

    handleFileSelect(event) {
      const files = Array.from(event.target.files || []);
      if (files.length) this.uploadFiles(files);
      event.target.value = "";
    },

    handleDrop(event) {
      this.dragActive = false;
      const files = Array.from(event.dataTransfer.files || []);
      if (files.length) this.uploadFiles(files);
    },

    uploadFiles(files) {
      const formData = new FormData();
      files.forEach((f) => formData.append("files", f));
      formData.append("workspace", this.workspace);
      formData.append("access_level", this.uploadAccessLevel);
      formData.append("redact_pii", String(this.redactPii));

      this.uploading = true;
      this.uploadProgress = 0;
      this.uploadStatusText = `Uploading ${files.length} PDF(s)...`;

      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/v1/documents/upload");
      if (this.token) {
        xhr.setRequestHeader("Authorization", `Bearer ${this.token}`);
      }

      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
          this.uploadProgress = Math.round((e.loaded / e.total) * 100);
        }
      };

      xhr.onload = async () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          const job = JSON.parse(xhr.responseText);
          this.uploadStatusText = "Indexing & running security guards...";
          await this.pollJob(job.job_id);
        } else {
          let detail = "Upload rejected.";
          try {
            detail = JSON.parse(xhr.responseText).detail || detail;
          } catch {}
          this.showToast(detail, "error");
          this.uploading = false;
        }
      };

      xhr.onerror = () => {
        this.showToast("Network error during upload.", "error");
        this.uploading = false;
      };

      xhr.send(formData);
    },

    async pollJob(jobId) {
      for (let i = 0; i < 60; i++) {
        const res = await fetch(`/api/v1/documents/jobs/${jobId}`, {
          headers: this.authHeaders(),
        });
        if (!res.ok) break;
        const job = await res.json();
        if (["completed", "partial_failure", "failed"].includes(job.status)) {
          this.uploading = false;
          const dupCount = job.files.filter((f) => f.status === "skipped_duplicate").length;
          const okCount = job.files.filter((f) => f.status === "completed").length;
          this.showToast(`Ingestion ${job.status}: ${okCount} indexed, ${dupCount} deduplicated`);
          await this.fetchDocuments();
          return;
        }
        await new Promise((r) => setTimeout(r, 400));
      }
      this.uploading = false;
      await this.fetchDocuments();
    },

    async deleteDocument(docId) {
      const res = await fetch(
        `/api/v1/documents/${encodeURIComponent(docId)}?workspace=${encodeURIComponent(this.workspace)}`,
        { method: "DELETE", headers: this.authHeaders() }
      );
      if (res.ok) {
        this.showToast("Document removed from ChromaDB");
        await this.fetchDocuments();
      } else {
        const err = await res.json().catch(() => ({}));
        this.showToast(err.detail || "Delete denied", "error");
      }
    },

    resetSession() {
      this.sessionId = crypto.randomUUID();
      this.messages = [];
      this.inspectorOpen = false;
      this.activeSource = null;
      this.showToast("Started a fresh conversation session");
    },

    async sendMessage() {
      const question = this.promptInput.trim();
      if (!question || this.streaming) return;

      this.promptInput = "";
      this.messages.push({ role: "user", content: question });
      const assistantMsg = {
        role: "assistant",
        content: "",
        sources: [],
        originalQuestion: question,
        standaloneQuestion: null,
      };
      this.messages.push(assistantMsg);
      const msgIdx = this.messages.length - 1;
      this.streaming = true;
      this.scrollToBottom();

      try {
        const response = await fetch("/api/v1/chat/stream", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            ...this.authHeaders(),
          },
          body: JSON.stringify({
            question,
            workspace: this.workspace,
            session_id: this.sessionId,
          }),
        });

        if (!response.ok) {
          const err = await response.json().catch(() => ({ detail: "Request failed" }));
          if (err.error === "prompt_injection_blocked") {
            this.metrics.promptGuard = "blocked";
          }
          this.messages[msgIdx].content = `**Blocked / Error**: ${err.detail || response.statusText}`;
          this.showToast(err.detail || "Request blocked", "error");
          this.streaming = false;
          return;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const events = buffer.split("\n\n");
          buffer = events.pop() || "";

          for (const rawEvent of events) {
            const lines = rawEvent.split("\n");
            let evtName = "message";
            let evtData = "";
            for (const line of lines) {
              if (line.startsWith("event: ")) evtName = line.slice(7).trim();
              if (line.startsWith("data: ")) evtData += line.slice(6);
            }
            if (!evtData) continue;
            const payload = JSON.parse(evtData);

            if (evtName === "metadata") {
              this.messages[msgIdx].standaloneQuestion = payload.standalone_question;
              this.metrics.latencyMs = payload.retrieval_latency_ms;
              if (payload.guardrail_status) {
                this.metrics.promptGuard = payload.guardrail_status.prompt_injection_guard;
                this.metrics.piiGuard = payload.guardrail_status.pii_guard;
              }
            } else if (evtName === "token") {
              this.messages[msgIdx].content += payload.token;
              this.scrollToBottom();
            } else if (evtName === "citations") {
              this.messages[msgIdx].sources = payload.sources || [];
              if (payload.retrieval_latency_ms !== undefined) {
                this.metrics.latencyMs = payload.retrieval_latency_ms;
              }
              if (payload.guardrail_status) {
                this.metrics.promptGuard = payload.guardrail_status.prompt_injection_guard;
                this.metrics.piiGuard = payload.guardrail_status.pii_guard;
              }
            } else if (evtName === "error") {
              this.showToast(payload.detail || "Streaming error", "error");
            }
          }
        }
      } catch (err) {
        this.messages[msgIdx].content = "Error communicating with TraceRAG API.";
        this.showToast("Streaming connection failed", "error");
      } finally {
        this.streaming = false;
        this.scrollToBottom();
      }
    },

    renderAnswerHtml(content, sources) {
      if (!content) return '<span class="animate-pulse text-slate-500">Thinking...</span>';
      const escaped = escapeHtml(content);
      let html = window.marked ? window.marked.parse(escaped) : escaped;
      html = html.replace(/\[(\d+)\]/g, (match, numStr) => {
        const num = Number(numStr);
        const exists = (sources || []).some((s) => s.citation_id === num);
        if (!exists) return match;
        return `<button type="button" class="citation-badge" data-citation-id="${num}">[${num}]</button>`;
      });
      return html;
    },

    handleCitationClick(event, sources) {
      const btn = event.target.closest(".citation-badge");
      if (!btn || !sources) return;
      const cid = Number(btn.getAttribute("data-citation-id"));
      const matched = sources.find((s) => s.citation_id === cid);
      if (matched) {
        this.openSource(matched, sources);
      }
    },

    openSource(source, sourceList) {
      this.activeSource = source;
      this.activeSourceList = sourceList || [source];
      this.inspectorOpen = true;
    },

    scrollToBottom() {
      this.$nextTick(() => {
        const el = this.$refs.chatFeed;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },
  };
}
