/* DRISHTI site: hero search scene, reveals, tabs, FAQ. Data comes from data.js (real model outputs). */
(() => {
  const D = window.DRISHTI;
  const root = document.documentElement;
  root.classList.add("js");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const EASE = "cubic-bezier(.2,.8,.2,1)";
  const $ = (s, el = document) => el.querySelector(s);
  const tidy = (t) => t.replace(/([,.])(?=\S)/g, "$1 ").replace(/\s+/g, " ").trim();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function tile(src, { rank = null, hit = false } = {}) {
    const li = document.createElement("li");
    li.className = "tile" + (hit ? " is-hit" : "");
    li.innerHTML = `<img src="${src}" alt="" loading="lazy" decoding="async"><span class="tile__n">${rank ? "#" + rank : ""}</span>`;
    return li;
  }

  /* ---------------- nav ---------------- */
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("is-scrolled", scrollY > 40);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  const links = [...document.querySelectorAll(".nav__links a")];
  const spy = new IntersectionObserver((es) => es.forEach((e) => {
    if (!e.isIntersecting) return;
    links.forEach((a) => a.setAttribute("aria-current", String(a.hash === "#" + e.target.id)));
  }), { rootMargin: "-45% 0px -50% 0px" });
  ["story", "steps", "mistakes", "languages", "evidence"].forEach((id) => spy.observe(document.getElementById(id)));

  /* ---------------- reveals ---------------- */
  const io = new IntersectionObserver((es) => es.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("is-in"); io.unobserve(e.target); }
  }), { threshold: 0.15, rootMargin: "0px 0px -50px 0px" });
  document.querySelectorAll(".reveal").forEach((el) => io.observe(el));

  /* ---------------- hero: the search scene ---------------- */
  const wall = $("#scan-wall");
  const textEl = $("#scan-text");
  const msEl = $("#scan-ms");
  const query = tidy(D.en.text);
  const results = D.en.ours.map((r, i) => ({ src: r.img, rank: i + 1, hit: r.hit }));
  const used = new Set(results.map((r) => r.src));
  const extras = D.wall.filter((s) => !used.has(s)).slice(0, 24 - results.length).map((src) => ({ src, rank: null, hit: false }));
  const items = [...results, ...extras].map((it) => ({ ...it, el: tile(it.src) }));
  items.forEach((it) => { it.el.querySelector(".tile__n").textContent = it.rank ? "#" + it.rank : ""; });

  function place(order) {                       // FLIP re-order
    const first = new Map(items.map((it) => [it, it.el.getBoundingClientRect()]));
    order.forEach((it) => wall.appendChild(it.el));
    if (reduce) return;
    order.forEach((it, k) => {
      const a = first.get(it), b = it.el.getBoundingClientRect();
      const dx = a.left - b.left, dy = a.top - b.top;
      if (dx || dy) it.el.animate([{ transform: `translate(${dx}px,${dy}px)` }, { transform: "none" }],
        { duration: 760, easing: EASE, delay: Math.min(k * 12, 180) });
    });
  }
  function rankAt(p, rng) {                     // p: how much of the description has been read
    const score = (it) => (it.rank ? (13 - it.rank) / 12 : 0) * p + rng() * (1 - p) * 0.95;
    return [...items].sort((a, b) => score(b) - score(a));
  }
  function mulberry(seed) {
    return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function mark(order, p) {
    const top = p >= 1 ? 12 : Math.round(12 * p * 0.8);
    order.forEach((it, k) => {
      it.el.classList.toggle("is-ranked", k < top);
      it.el.classList.toggle("is-hit", p >= 1 && it.hit);
      it.el.classList.toggle("is-gone", p >= 1 && !it.rank);
    });
  }
  function final() {
    const order = rankAt(1, mulberry(1));
    place(order); mark(order, 1);
    textEl.textContent = query; textEl.classList.add("is-done");
    msEl.textContent = "10 ms";
  }

  let running = false, visible = true, cycle = 0;
  async function play() {
    if (running) return;
    running = true;
    while (visible && !document.hidden) {
      const rng = mulberry(++cycle * 97);
      textEl.textContent = ""; textEl.classList.remove("is-done"); msEl.textContent = "— ms";
      let order = rankAt(0, rng); place(order); mark(order, 0);
      await sleep(900);
      const stops = new Set([...query.matchAll(/[,.]/g)].map((m) => m.index));
      for (let i = 0; i < query.length && visible; i++) {
        textEl.textContent = query.slice(0, i + 1);
        if (stops.has(i)) {
          const p = (i + 1) / query.length;
          order = rankAt(p >= 0.98 ? 1 : p, rng); place(order); mark(order, p >= 0.98 ? 1 : p);
          msEl.textContent = 9 + Math.round(rng() * 3) + " ms";
          await sleep(420);
        }
        await sleep(query[i] === " " ? 34 : 24);
      }
      order = rankAt(1, rng); place(order); mark(order, 1);
      textEl.classList.add("is-done"); msEl.textContent = "10 ms";
      await sleep(5200);
    }
    running = false;
  }
  items.forEach((it) => wall.appendChild(it.el));
  if (reduce) final();
  else {
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) play(); }, { threshold: 0.2 }).observe($(".scan"));
    document.addEventListener("visibilitychange", () => { if (!document.hidden && visible) play(); });
  }

  /* ---------------- shared: segmented switch ---------------- */
  function switcher(el, onPick) {
    const btns = [...el.querySelectorAll("button")], thumb = $(".switch__thumb", el);
    const move = (b) => { thumb.style.width = b.offsetWidth + "px"; thumb.style.transform = `translateX(${b.offsetLeft}px)`; };
    btns.forEach((b) => b.addEventListener("click", () => {
      btns.forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      move(b); onPick(b);
    }));
    el.addEventListener("keydown", (e) => {
      const i = btns.indexOf(document.activeElement);
      if (i < 0 || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      const n = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
      n.focus(); n.click();
    });
    const sel = () => btns.find((b) => b.getAttribute("aria-selected") === "true");
    addEventListener("resize", () => move(sel()));
    document.fonts && document.fonts.ready.then(() => move(sel()));
    move(sel());
  }
  function strip(ol, list, n = 12) {
    ol.classList.remove("is-swapping"); void ol.offsetWidth;
    ol.replaceChildren(...list.slice(0, n).map((r, k) => { const t = tile(r.img, { rank: k + 1, hit: r.hit }); t.style.setProperty("--k", k); return t; }));
    if (!reduce) ol.classList.add("is-swapping");
  }
  const rankText = (r) => `Right person at <b>#${r}</b>`;

  /* ---------------- CH4: witness mistakes ---------------- */
  function diff(a, b) {                          // word-level LCS: what the witness changed
    const x = tidy(a).split(" "), y = tidy(b).split(" ");
    const L = Array.from({ length: x.length + 1 }, () => new Array(y.length + 1).fill(0));
    for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--)
      L[i][j] = x[i] === y[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const out = []; let i = 0, j = 0;
    while (i < x.length || j < y.length) {
      if (i < x.length && j < y.length && x[i] === y[j]) { out.push(x[i]); i++; j++; }
      else if (i < x.length && (j === y.length || L[i + 1][j] >= L[i][j + 1])) { out.push(`<del>${x[i]}</del>`); i++; }
      else { out.push(`<ins>${y[j]}</ins>`); j++; }
    }
    return out.join(" ").replace(/<\/del> <del>/g, " ").replace(/<\/ins> <ins>/g, " ");
  }
  const mis = { en: D.en, mistake: D.mistake };
  function showMistake(key) {
    const d = mis[key];
    $("#mis-text").innerHTML = key === "en" ? "“" + tidy(d.text) + "”" : "“" + diff(D.mistake.clean, d.text) + "”";
    strip($("#mis-ours"), d.ours); strip($("#mis-base"), d.base);
    $("#mis-rank-ours").innerHTML = rankText(d.rank.ours);
    $("#mis-rank-base").innerHTML = rankText(d.rank.base);
  }
  switcher($("#mistakes .switch"), (b) => showMistake(b.dataset.mis));
  showMistake("en");
  const bg = $(".mistakes__bg");
  bg.replaceChildren(...D.wall.concat(D.wall).map((src) => { const i = new Image(); i.src = src; i.alt = ""; i.loading = "lazy"; return i; }));

  /* ---------------- CH5: languages ---------------- */
  function showLang(key) {
    const d = D[key];
    const t = $("#lang-text");
    t.textContent = d.text; t.lang = key === "hi" ? "hi" : "kn-Latn";
    t.classList.toggle("deva", key === "hi");
    $("#lang-via").textContent = "“" + tidy(d.via) + "”";
    strip($("#lang-ours"), d.ours, 6); strip($("#lang-tr"), d.tr, 6);
    $("#lang-rank-ours").innerHTML = rankText(d.rank.ours);
    $("#lang-rank-tr").innerHTML = rankText(d.rank.tr);
  }
  switcher($("#languages .switch"), (b) => showLang(b.dataset.lang));
  showLang("hi");

  /* ---------------- FAQ: smooth accordion ---------------- */
  document.querySelectorAll(".faq__item").forEach((d) => {
    d.classList.add("js-faq");
    const body = $(".faq__body", d);
    $("summary", d).addEventListener("click", (e) => {
      e.preventDefault();
      if (d.open) {
        d.classList.remove("is-open");
        const done = () => { if (!d.classList.contains("is-open")) d.open = false; };
        reduce ? done() : body.addEventListener("transitionend", done, { once: true });
      } else {
        d.open = true;
        requestAnimationFrame(() => requestAnimationFrame(() => d.classList.add("is-open")));
      }
    });
  });
})();
