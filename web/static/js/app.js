/* QCMius — comportements des pages (sans dépendance). */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  function toast(message, isError) {
    const el = document.createElement("div");
    el.className = "toast" + (isError ? " err" : "");
    el.textContent = message;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), isError ? 6000 : 3000);
  }

  async function api(url, options) {
    const opts = Object.assign({ method: "POST" }, options || {});
    if (opts.json !== undefined) {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify(opts.json);
      delete opts.json;
    }
    const response = await fetch(url, opts);
    if (response.status === 204) return {};
    let data = {};
    try { data = await response.json(); } catch (e) { /* réponse vide */ }
    if (!response.ok) throw new Error(data.erreur || "Erreur " + response.status);
    return data;
  }

  function busy(button, label) {
    button.disabled = true;
    button.dataset.label = button.innerHTML;
    button.innerHTML = '<span class="spinner"></span> ' + label;
  }
  function idle(button) {
    button.disabled = false;
    if (button.dataset.label) button.innerHTML = button.dataset.label;
  }

  /* Filtre par onglet + recherche sur les lignes d'un tableau. */
  function tableFilter(table, matchTab) {
    const tabs = $$("#filter-tabs .tab");
    const search = $("#search");
    let current = "all";
    function apply() {
      const q = (search && search.value || "").trim().toLowerCase();
      $$("tbody tr[data-text]", table).forEach((row) => {
        const okTab = current === "all" || matchTab(row, current);
        const okText = !q || row.dataset.text.includes(q);
        row.hidden = !(okTab && okText);
      });
    }
    tabs.forEach((tab) => tab.addEventListener("click", () => {
      tabs.forEach((t) => t.classList.toggle("active", t === tab));
      current = tab.dataset.filter;
      apply();
    }));
    if (search) search.addEventListener("input", apply);
  }

  /* ------------------------------------------------------------ Supports */
  function initSupports() {
    tableFilter($("#supports-table"), (row, f) => row.dataset.matiere === f);
    const zone = $("#dropzone");
    const input = $("#file-input");
    const status = $("#upload-status");

    async function upload(file) {
      if (!file) return;
      if (!file.name.toLowerCase().endsWith(".pdf")) { toast("Seuls les fichiers PDF sont acceptés.", true); return; }
      const form = new FormData();
      form.append("fichier", file);
      status.innerHTML = '<span class="spinner dark" style="display:inline-block;vertical-align:middle"></span> Extraction de « ' + file.name + ' »…';
      try {
        const support = await api("/api/supports", { body: form });
        const msg = support.statut === "pret"
          ? support.passages + " phrases exploitables extraites."
          : "Importé, mais trop peu de texte exploitable (" + support.passages + " phrases).";
        toast(msg);
        setTimeout(() => location.reload(), 900);
      } catch (error) {
        status.textContent = "";
        toast(error.message, true);
      }
    }
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    input.addEventListener("change", () => upload(input.files[0]));
    ["dragenter", "dragover"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add("drag"); }));
    ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove("drag"); }));
    zone.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
  }

  /* ------------------------------------------------------------ Générer */
  function initGenerate() {
    const form = $("#generate-form");
    const count = $("#nombre");
    $$("[data-step]", form).forEach((b) => b.addEventListener("click", () => {
      const value = Math.max(1, Math.min(60, (parseInt(count.value, 10) || 10) + parseInt(b.dataset.step, 10)));
      count.value = value;
    }));
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const button = $("button[type=submit]", form);
      const error = $("#generate-error");
      error.hidden = true;
      const gemini = $("#gemini");
      const payload = {
        support: $("#support").value,
        nombre: parseInt(count.value, 10) || 10,
        titre: $("#titre").value,
        gemini: !!(gemini && gemini.checked && !gemini.disabled),
      };
      busy(button, payload.gemini ? "Génération et validation Gemini…" : "Génération…");
      try {
        const result = await api("/api/qcm", { json: payload });
        location.href = result.url;
      } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        idle(button);
      }
    });
  }

  /* ------------------------------------------------------------ Mes QCM */
  function initSets() {
    const table = $("#sets-table");
    tableFilter(table, (row, f) => (f === "favori" ? row.dataset.favori === "oui" : row.dataset.statut === f));
    table.addEventListener("click", async (e) => {
      const button = e.target.closest("[data-action]");
      if (!button) return;
      const row = button.closest("tr");
      const id = row.dataset.id;
      const action = button.dataset.action;
      try {
        if (action === "favori") {
          const data = await api("/api/qcm/" + id + "/favori");
          button.classList.toggle("on", data.favori);
          row.dataset.favori = data.favori ? "oui" : "non";
        } else if (action === "dupliquer") {
          await api("/api/qcm/" + id + "/dupliquer");
          location.reload();
        } else if (action === "supprimer") {
          const title = $(".title", row).textContent.trim();
          if (!confirm("Supprimer définitivement « " + title + " » et ses entraînements ?")) return;
          await api("/api/qcm/" + id, { method: "DELETE" });
          row.remove();
          toast("QCM supprimé.");
        }
      } catch (err) {
        toast(err.message, true);
      }
    });
  }

  /* ------------------------------------------------------------ Validation */
  function initValidation() {
    const card = $("#question-card");
    const base = "/api/qcm/" + card.dataset.set + "/questions/" + card.dataset.question;
    const jump = $("#jump");
    jump.addEventListener("change", () => { location.search = "?q=" + jump.value; });

    $$("[data-decision]", card).forEach((button) => button.addEventListener("click", async () => {
      const decision = button.dataset.decision || null;
      busy(button, "…");
      try {
        await api(base, { json: { decision } });
        const params = new URLSearchParams(location.search);
        const current = parseInt(params.get("q") || "1", 10);
        const total = jump.options.length;
        // Après une décision, passer à la question suivante.
        location.search = "?q=" + (decision && current < total ? current + 1 : current);
      } catch (err) {
        idle(button);
        toast(err.message, true);
      }
    }));

    const box = $("#edit-box");
    $("#edit-toggle").addEventListener("click", () => box.classList.toggle("open"));
    box.addEventListener("submit", async (e) => {
      e.preventDefault();
      const checked = $("input[name=correct]:checked", box);
      try {
        await api(base, { json: {
          question: $("#edit-question").value,
          options: $$("input[name=option]", box).map((i) => i.value),
          correct_index: checked ? parseInt(checked.value, 10) : -1,
        } });
        location.reload();
      } catch (err) {
        toast(err.message, true);
      }
    });
  }

  /* ------------------------------------------------------------ Entraînement */
  function initQuiz() {
    const quiz = $("#quiz");
    const cards = $$(".quiz-q", quiz);
    const gridButtons = $$("#q-grid [data-goto]");
    const answers = {};
    const marked = new Set();
    const started = Date.now();
    let index = 0;

    const timer = $("#timer");
    const tick = () => {
      const s = Math.floor((Date.now() - started) / 1000);
      timer.textContent = String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
    };
    setInterval(tick, 1000);

    function render() {
      cards.forEach((c, i) => { c.hidden = i !== index; });
      $("#q-index").textContent = index + 1;
      $("#q-progress").style.width = (100 * (index + 1) / cards.length) + "%";
      $("#prev").disabled = index === 0;
      const last = index === cards.length - 1;
      $("#next").hidden = last;
      $("#skip").hidden = last;
      $("#finish").hidden = !last;
      gridButtons.forEach((b, i) => {
        const id = cards[i].dataset.id;
        b.style.background = marked.has(id) ? "#fdf3e1" : (answers[id] !== undefined ? "var(--primary)" : "");
        b.style.color = answers[id] !== undefined && !marked.has(id) ? "#fff" : "";
        b.style.borderColor = i === index ? "var(--primary)" : (marked.has(id) ? "#f5b301" : "transparent");
      });
    }

    cards.forEach((card) => {
      $$("input[type=radio]", card).forEach((radio) => radio.addEventListener("change", () => {
        answers[card.dataset.id] = parseInt(radio.value, 10);
        $$(".option", card).forEach((o) => o.classList.toggle("selected", o.contains(radio)));
        render();
      }));
      $(".bookmark", card).addEventListener("click", (e) => {
        const id = card.dataset.id;
        if (marked.has(id)) marked.delete(id); else marked.add(id);
        e.currentTarget.style.color = marked.has(id) ? "#f5b301" : "";
        render();
      });
    });

    $("#prev").addEventListener("click", () => { if (index > 0) { index--; render(); } });
    $("#next").addEventListener("click", () => { if (index < cards.length - 1) { index++; render(); } });
    $("#skip").addEventListener("click", () => { if (index < cards.length - 1) { index++; render(); } });
    gridButtons.forEach((b) => b.addEventListener("click", () => { index = parseInt(b.dataset.goto, 10); render(); }));

    async function finish(button) {
      const missing = cards.filter((c) => answers[c.dataset.id] === undefined).length;
      if (missing && !confirm(missing + " question(s) sans réponse seront comptées fausses. Terminer ?")) return;
      const payload = {};
      cards.forEach((c) => { payload[c.dataset.id] = answers[c.dataset.id] === undefined ? null : answers[c.dataset.id]; });
      busy(button, "Correction…");
      try {
        const data = await api("/api/qcm/" + quiz.dataset.set + "/correction", {
          json: { reponses: payload, duree_s: Math.round((Date.now() - started) / 1000) },
        });
        location.href = data.url;
      } catch (err) {
        idle(button);
        toast(err.message, true);
      }
    }
    $("#finish").addEventListener("click", (e) => finish(e.currentTarget));
    $("#finish-side").addEventListener("click", (e) => finish(e.currentTarget));
    render();
  }

  window.QCM = { initSupports, initGenerate, initSets, initValidation, initQuiz, toast };
})();
