(function () {
  "use strict";
  var root = document.documentElement, D = window.SB_DATA;
  var reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  $("theme-btn").addEventListener("click", function () {
    var t = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("sb-theme", t); } catch (e) {}
  });

  function chunkOf(file, i) { return D.chunks.filter(function (c) { return c.file === file && c.i === i; })[0]; }
  function label(c) { return c.file + (c.h ? " - " + c.h : "") + " (chunk " + c.i + ")"; }
  function body(c) { return c.t.replace(/^#{1,6}\s+.+\n?/, "").trim() || c.t; }

  /* ================= hero: the README's example, with the real chunk numbers ================= */
  var HERO_Q = "What are my thoughts on machine learning?";
  var HERO_A = "Based on your notes, you view machine learning as transformative across industries, with a key focus on interpretability, fairness, and robustness. You emphasize the importance of understanding mathematical foundations rather than just using libraries. You're particularly interested in supervised learning for NLP tasks and find reinforcement learning fascinating for game AI and robotics.";
  var HERO_C = [chunkOf("ai/machine_learning.md", 6), chunkOf("ai/machine_learning.md", 3), chunkOf("ai/machine_learning.md", 5)];
  $("hero-cards").innerHTML = HERO_C.map(function (c) {
    return '<div class="icard"><div class="tag"><span>' + esc(c.h) + "</span><em>" + esc(c.file) + ", chunk " + c.i + "</em></div><p>" + esc(body(c)) + "</p></div>";
  }).join("");
  $("hero-answer-text").textContent = HERO_A;
  $("hero-cites").innerHTML = HERO_C.map(function (c) { return "<li>" + esc(label(c)) + "</li>"; }).join("");
  var heroTimers = [];
  function heroPlay() {
    heroTimers.forEach(clearTimeout); heroTimers = [];
    var q = $("hero-q"), cards = $("hero-cards").children, ans = $("hero-answer");
    q.textContent = ""; [].forEach.call(cards, function (c) { c.classList.remove("in"); }); ans.classList.remove("in");
    if (reduced) { q.textContent = HERO_Q; [].forEach.call(cards, function (c) { c.classList.add("in"); }); ans.classList.add("in"); return; }
    var t = 300;
    HERO_Q.split("").forEach(function (ch, i) { heroTimers.push(setTimeout(function () { q.textContent = HERO_Q.slice(0, i + 1); }, t += 38)); });
    t += 450;
    [].forEach.call(cards, function (c, i) { heroTimers.push(setTimeout(function () { c.classList.add("in"); }, t + i * 260)); });
    heroTimers.push(setTimeout(function () { ans.classList.add("in"); }, t + 1100));
  }
  heroPlay();
  if (!reduced) setInterval(function () { if (!document.hidden && $("hero-answer").getBoundingClientRect().bottom > 0 && $("hero-answer").getBoundingClientRect().top < innerHeight) heroPlay(); }, 16000);

  /* ================= index: source with cut marks, and its cards ================= */
  var curFile = D.notes[0].file;
  $("files").innerHTML = D.notes.map(function (n) {
    var k = D.chunks.filter(function (c) { return c.file === n.file; }).length;
    return '<button type="button" role="tab" data-f="' + esc(n.file) + '" aria-selected="' + (n.file === curFile) + '">' + esc(n.file) + "<b>" + k + "</b></button>";
  }).join("");
  $("files").addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) showFile(b.dataset.f); });
  function showFile(f) {
    curFile = f;
    $("files").querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-selected", String(b.dataset.f === f)); });
    var note = D.notes.filter(function (n) { return n.file === f; })[0], cs = D.chunks.filter(function (c) { return c.file === f; });
    $("paper-head").innerHTML = "<span>notes/" + esc(f) + "</span><span>" + note.text.length + " chars, split by " + (note.type === ".md" ? "headings" : "paragraphs") + "</span>";
    // place each chunk back in the source; chunks are stripped substrings, in order
    var html = "", at = 0, src = note.text;
    cs.forEach(function (c, k) {
      var p = src.indexOf(c.t, at);
      if (p < 0) return;
      html += esc(src.slice(at, p).replace(/^\n+|\n+$/g, k ? "" : "$&"));
      if (k) html += '<span class="cut" aria-hidden="true"></span>';
      html += '<span class="seg" data-c="' + c.i + '">' + esc(c.t) + "</span>";
      at = p + c.t.length;
    });
    html += esc(src.slice(at).replace(/\s+$/, ""));
    $("source").innerHTML = html;
    $("cards").innerHTML = cs.map(function (c, k) {
      var tiny = c.t.length < 40;
      return '<div class="ccard' + (tiny ? " tiny" : "") + '" data-c="' + c.i + '" style="animation-delay:' + (k * 50) + 'ms"><div class="meta"><span>chunk ' + c.i + (c.h ? " &middot; " + esc(c.h) : "") + "</span><em>" + c.t.length + " chars" + (tiny ? ' <span class="warn">title only</span>' : "") + "</em></div><p>" + esc(body(c).replace(/\n\s*\n/g, "\n")) + "</p></div>";
    }).join("");
  }
  function hot(i, on) {
    document.querySelectorAll('#source .seg[data-c="' + i + '"], #cards .ccard[data-c="' + i + '"]').forEach(function (el) { el.classList.toggle("hot", on); });
  }
  ["cards", "source"].forEach(function (id) {
    $(id).addEventListener("mouseover", function (e) { var el = e.target.closest("[data-c]"); if (el) hot(el.dataset.c, true); });
    $(id).addEventListener("mouseout", function (e) { var el = e.target.closest("[data-c]"); if (el) hot(el.dataset.c, false); });
  });
  showFile(curFile);
  var lens = D.chunks.map(function (c) { return c.t.length; });
  $("tally").textContent = D.notes.length + " notes became " + D.chunks.length + " chunks, " + Math.round(lens.reduce(function (a, b) { return a + b; }, 0) / lens.length) + " characters on average, longest " + Math.max.apply(null, lens) + ". " + lens.filter(function (n) { return n < 40; }).length + " are only a heading.";

  /* ================= ask: a TF-IDF stand-in for the embedding ================= */
  var STOP = "a an and are as at be been but by can do does for from has have how i i'm if in into is it its just me more my no not of on or our so such that the their them then there these they this to too was we were what when where which who why will with you your about tell than very also".split(" ");
  function tokens(s) {
    return s.toLowerCase().replace(/['’]s\b/g, "").replace(/[^a-z0-9]+/g, " ").split(" ").filter(function (w) { return w.length > 1 && STOP.indexOf(w) < 0; }).map(function (w) {
      if (w.length > 4 && /ies$/.test(w)) return w.slice(0, -3) + "y";
      if (w.length > 3 && /s$/.test(w) && !/ss$/.test(w)) return w.slice(0, -1);
      return w;
    });
  }
  var N = D.chunks.length, DF = {}, IDF = {}, maxIdf = 0;
  var TOK = D.chunks.map(function (c) { var t = tokens(c.t); Object.keys(t.reduce(function (o, w) { o[w] = 1; return o; }, {})).forEach(function (w) { DF[w] = (DF[w] || 0) + 1; }); return t; });
  Object.keys(DF).forEach(function (w) { IDF[w] = Math.log((N + 1) / (DF[w] + 1)) + 1; if (IDF[w] > maxIdf) maxIdf = IDF[w]; });
  function vec(toks) {
    var v = {}, n = 0;
    toks.forEach(function (w) { v[w] = (v[w] || 0) + 1; });
    Object.keys(v).forEach(function (w) { v[w] *= (IDF[w] || maxIdf); n += v[w] * v[w]; }); // unknown words get their own direction
    n = Math.sqrt(n) || 1; Object.keys(v).forEach(function (w) { v[w] /= n; });
    return v;
  }
  var VEC = TOK.map(vec);
  function dist(q, c) { if (!Object.keys(q).length) return 2; var dot = 0; Object.keys(q).forEach(function (w) { if (c[w]) dot += q[w] * c[w]; }); return Math.max(0, 2 - 2 * dot); }

  // rag_pipeline.py, verbatim
  var SYSTEM_PROMPT = "You are a helpful assistant that answers questions based STRICTLY on the provided context from the user's notes.\n\nCRITICAL RULES:\n1. Answer ONLY using information from the provided context\n2. If the context doesn't contain enough information to answer the question, respond with: \"I don't have enough information in your notes to answer this question.\"\n3. Do not use external knowledge or make assumptions\n4. When referencing information, be specific about which note it comes from\n5. If multiple notes contain relevant information, synthesize them clearly\n\nYour goal is to help the user understand what's in their notes, not to provide general knowledge.";
  var FALLBACK = "I couldn't find any relevant information in your notes to answer this question.";
  var EXAMPLES = ["What are my thoughts on machine learning?", "Tell me about the Zettelkasten method", "How do deep learning and neural networks relate?", "What is quantum computing?"];
  $("examples").innerHTML = EXAMPLES.map(function (q) { return '<button type="button">' + esc(q) + "</button>"; }).join("");
  $("examples").addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) { $("question").value = b.textContent; search(); } });

  var tab = "cli", last = null;
  function search() {
    var q = $("question").value.trim() || EXAMPLES[0], th = +$("th").value, k = +$("k").value;
    $("th-val").textContent = th.toFixed(2); $("k-val").textContent = k;
    var qv = vec(tokens(q));
    var all = D.chunks.map(function (c, i) { return { c: c, d: dist(qv, VEC[i]), i: i }; }).sort(function (a, b) { return a.d - b.d || a.i - b.i; });
    var top = all.slice(0, Math.min(k, N));
    top.forEach(function (r) { r.keep = r.d < th || th === 0; });
    var kept = top.filter(function (r) { return r.keep; });
    last = { q: q, th: th, top: top, kept: kept };
    $("rank-sub").textContent = kept.length + " of " + top.length + " kept";
    var MAX = 2.4;
    $("ranked").innerHTML = top.map(function (r) {
      return '<li class="hit' + (r.keep ? "" : " dropped") + '"><div class="meta"><span>' + esc(r.c.file) + (r.c.h ? " &middot; " + esc(r.c.h) : "") + " (" + r.c.i + ')</span><span class="dist">d&sup2; ' + r.d.toFixed(2) + (r.keep ? " kept" : " dropped") + "</span></div><p>" + esc(body(r.c)) + '</p><div class="bar"><i style="width:' + Math.min(100, r.d / MAX * 100) + '%"></i>' + (th ? '<s style="left:' + Math.min(100, th / MAX * 100) + '%"></s>' : "") + "</div></li>";
    }).join("") || '<li class="none">No chunks.</li>';
    if (!kept.length) $("ranked").insertAdjacentHTML("afterend", "");
    renderOut(); setIcon(kept.length);
  }
  function renderOut() {
    if (!last) return;
    var L = last, o = "";
    if (tab === "cli") {
      var bar = '<span class="rule">================================================================================</span>';
      o = '<span class="d">$ python src/main.py query "' + esc(L.q) + '"</span>\n📚 Loading vector store...\nVector store loaded from .faiss_index\nTotal documents: ' + N + "\n\n🔎 Searching for: " + esc(L.q) + "\n\n" + bar + '\n<span class="h">ANSWER</span>\n' + bar + "\n";
      o += L.kept.length ? '<span class="d">[gpt-4o-mini writes the answer here, from the ' + L.kept.length + " chunk" + (L.kept.length > 1 ? "s" : "") + " in the prompt tab. This page does not call the model.]</span>\n" : esc(FALLBACK) + "\n";
      if (L.kept.length) {
        var seen = {}, n = 0;
        o += "\n" + bar + '\n<span class="h">SOURCES</span>\n' + bar + "\n";
        L.kept.forEach(function (r) { var id = r.c.file + "::" + r.c.i; if (seen[id]) return; seen[id] = 1; o += (++n) + ". " + esc(r.c.file) + (r.c.h ? " - " + esc(r.c.h) : "") + " (chunk " + r.c.i + ")\n"; });
      }
    } else {
      if (!L.kept.length) o = '<span class="d">Nothing is sent. With no chunk under the threshold, rag_pipeline.py returns its fallback reply without calling the model:</span>\n\n' + esc(FALLBACK);
      else {
        var ctx = L.kept.map(function (r, i) { return '<span class="s">[Source ' + (i + 1) + ": " + esc(r.c.file) + (r.c.h ? " - " + esc(r.c.h) : "") + " (chunk " + r.c.i + ")]</span>\n" + esc(r.c.t); }).join("\n\n---\n\n");
        o = '<span class="h">system</span>\n' + esc(SYSTEM_PROMPT) + '\n\n<span class="h">user</span>\nContext from notes:\n\n' + ctx + "\n\n---\n\nQuestion: " + esc(L.q) + "\n\nAnswer based ONLY on the context above:\n\n" + '<span class="d">model=gpt-4o-mini  temperature=0.3  max_tokens=500</span>';
      }
    }
    $("out").innerHTML = o;
  }
  document.querySelector(".out-tabs").addEventListener("click", function (e) {
    var b = e.target.closest("button"); if (!b) return; tab = b.dataset.tab;
    this.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-selected", String(x === b)); });
    renderOut();
  });
  $("ask-form").addEventListener("submit", function (e) { e.preventDefault(); search(); });
  $("th").addEventListener("input", search); $("k").addEventListener("input", search);
  $("th-default").addEventListener("click", function () { $("th").value = 0.3; search(); });
  $("th-loose").addEventListener("click", function () { $("th").value = 1.7; search(); });
  search();

  /* ================= run it ================= */
  function cmd(t) { return '<div class="cmd"><pre>' + esc(t) + '</pre><button class="copy" type="button">Copy</button></div>'; }
  var WAYS = {
    cli: "<p>Build the index once, and again whenever your notes change.</p>" + cmd("python src/main.py index") + cmd('python src/main.py query "What are my thoughts on machine learning?"') + "<p>The index lands in <code>.faiss_index/</code> and the embedding cache in <code>embeddings_cache.pkl</code>, both in the folder you run from.</p>",
    api: '<p class="warnline">The README\'s <code>python src/api.py</code> and <code>uvicorn src.api:app</code> both fail to start (see the margin notes). From the repo root, this one works:</p>' + cmd("uvicorn api:app --app-dir src --port 8000") + cmd('curl -X POST http://localhost:8000/index\ncurl -X POST http://localhost:8000/query \\\n  -H "Content-Type: application/json" \\\n  -d \'{"question": "What are my thoughts on machine learning?"}\'') + "<p><code>GET /status</code> says whether an index exists; interactive docs are at <code>/docs</code>.</p>",
    web: "<p>Start the API as in the API tab, then the React app. It reads the API address from <code>VITE_API_URL</code>, which defaults to port 8000.</p>" + cmd("cd frontend\nnpm install\nnpm run dev") + "<p>Open <code>localhost:5173</code>, press Index Notes, then ask.</p>"
  };
  function showWay(w) { $("ways").querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-selected", String(b.dataset.way === w)); }); $("way-body").innerHTML = WAYS[w]; }
  $("ways").addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) showWay(b.dataset.way); });
  showWay("cli");

  document.addEventListener("click", function (e) {
    var b = e.target.closest(".copy"); if (!b) return;
    var text = b.parentElement.querySelector("pre").textContent;
    function done() { b.textContent = "Copied"; b.classList.add("done"); setTimeout(function () { b.textContent = "Copy"; b.classList.remove("done"); }, 1400); }
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {}); else done();
  });

  /* ================= tab icon: a pink badge with the number of sources found ================= */
  var fav = $("favicon"), searched = false;
  function setIcon(n) {
    if (!searched) { searched = true; return; } // leave the static icon until someone searches
    var svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect x="2" y="2" width="60" height="60" rx="14" fill="#2b46c9"/>' +
      '<path d="M14 16h28l8 8v26H14Z" fill="#fff"/><path d="M42 16v8h8Z" fill="#c9d2ff"/>' +
      '<path d="M20 30h24M20 36h24M20 42h16" stroke="#c9d2ff" stroke-width="2.4" stroke-linecap="round"/><path d="M14 16v34" stroke="#ff6aa8" stroke-width="2"/>' +
      '<circle cx="50" cy="15" r="11" fill="' + (n ? "#ff6aa8" : "#78809a") + '" stroke="#2b46c9" stroke-width="2.5"/><text x="50" y="19.5" text-anchor="middle" font-family="Arial,sans-serif" font-weight="700" font-size="13" fill="#fff">' + n + "</text></svg>";
    fav.href = "data:image/svg+xml," + encodeURIComponent(svg);
    document.title = n ? "(" + n + " source" + (n > 1 ? "s" : "") + ") Second Brain Lite" : "(no sources) Second Brain Lite";
  }
})();
