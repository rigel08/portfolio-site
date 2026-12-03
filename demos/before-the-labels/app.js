(function () {
  "use strict";
  Demo.chrome({ repo: "https://github.com/rigel08/ecg-foundation-model",
    footer: "Data: PTB-XL (Wagner et al. 2020, CC BY 4.0), test fold 10 records. " +
      'Model: <a href="https://huggingface.co/rigel08/before-the-labels-ecg-encoder" target="_blank" rel="noopener">rigel08/before-the-labels-ecg-encoder</a>.' });

  var CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"];
  var NAMES = { NORM: "Normal ECG", MI: "Myocardial infarction", STTC: "ST/T change",
                CD: "Conduction disturbance", HYP: "Hypertrophy" };
  var COLOR = ["#2a9d8f", "#e63946", "#f4a261", "#457b9d", "#8d5fd3"];
  var GREY = "#9ca3af";
  var LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  var T = 1000, WIN = 250, D = 256, STARTS = [0, 125, 250, 375, 500, 625, 750];
  var cfg, meta, lib, embs = {}, N, sess, last = null, busy = Promise.resolve();
  var st = Demo.status(document.getElementById("load"));
  var sel = document.getElementById("example");

  function mode() { return document.querySelector('input[name="mode"]:checked').value; }
  function chip(k) { return '<span class="chip"><i style="background:' + COLOR[k] + '"></i>' + CLASSES[k] + "</span>"; }

  /* library ECG i -> normalised (12, 1000) float32; Lead-I mode zeroes leads 2..12 after normalising */
  function prepare(i, m) {
    var out = new Float32Array(12 * T), base = i * T * 12;
    for (var j = 0; j < 12; j++) {
      if (m === "I" && j > 0) continue;
      var mu = cfg.per_lead_mean_mV[j], sd = cfg.per_lead_std_mV[j];
      for (var t = 0; t < T; t++) out[j * T + t] = (lib[base + t * 12 + j] / 1000 - mu) / sd;
    }
    return out;
  }

  /* the published protocol: 7 overlapping 2.5 s windows, embeddings averaged */
  async function embed(i, m) {
    var x = prepare(i, m), w = new Float32Array(STARTS.length * 12 * WIN);
    STARTS.forEach(function (s, k) {
      for (var j = 0; j < 12; j++) w.set(x.subarray(j * T + s, j * T + s + WIN), (k * 12 + j) * WIN);
    });
    var out = await sess.run({ x: new ort.Tensor("float32", w, [STARTS.length, 12, WIN]) });
    var e = out.embedding.data, v = new Float32Array(D);
    for (var k = 0; k < STARTS.length; k++) for (var d = 0; d < D; d++) v[d] += e[k * D + d] / STARTS.length;
    return v;
  }

  function cosine(a, B, j) {
    var dot = 0, na = 0, nb = 0, o = j * D;
    for (var d = 0; d < D; d++) { dot += a[d] * B[o + d]; na += a[d] * a[d]; nb += B[o + d] * B[o + d]; }
    return dot / Math.sqrt(na * nb);
  }

  function search(q, i, m) {
    var B = embs[m], sims = [];
    for (var j = 0; j < N; j++) if (j !== i) sims.push([j, cosine(q, B, j)]);
    sims.sort(function (a, b) { return b[1] - a[1]; });
    return sims.slice(0, 5);
  }

  /* ---------- drawing ---------- */
  var mapPts = [];   // library points in canvas px, for clicks
  function drawMap(r) {
    var cv = document.getElementById("map"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, P = 24;
    var mp = meta.map, ink = Demo.cssVar("--ink"), bg = Demo.cssVar("--bg");
    function px(k) { return [P + mp.x[k] * (W - 2 * P), P + (1 - mp.y[k]) * (H - 2 * P)]; }
    ctx.clearRect(0, 0, W, H);
    ctx.globalAlpha = 0.5;
    for (var k = 0; k < mp.x.length; k++) {
      var p = px(k); ctx.fillStyle = mp.cls[k] >= 0 ? COLOR[mp.cls[k]] : GREY;
      ctx.beginPath(); ctx.arc(p[0], p[1], 3.2, 0, 6.2832); ctx.fill();
    }
    ctx.globalAlpha = 1; mapPts = [];
    for (var i = 0; i < N; i++) {
      var q = px(meta.library.map_index[i]); mapPts.push(q);
      ctx.fillStyle = COLOR[meta.library.cls[i]]; ctx.strokeStyle = bg; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(q[0], q[1], 6, 0, 6.2832); ctx.fill(); ctx.stroke();
    }
    if (!r) return;
    var a = mapPts[r.i];
    ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.globalAlpha = 0.8;
    r.nn.forEach(function (n) { var b = mapPts[n[0]]; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
    ctx.globalAlpha = 1;
    r.nn.forEach(function (n) { var b = mapPts[n[0]]; ctx.beginPath(); ctx.arc(b[0], b[1], 9, 0, 6.2832); ctx.stroke(); });
    ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(a[0], a[1], 15, 0, 6.2832); ctx.stroke();
  }

  function trace(ctx, i, lead, x0, y0, w, h, n, mvRange) {
    var base = i * T * 12, half = mvRange / 2;
    ctx.beginPath();
    for (var t = 0; t < n; t++) {
      var v = Math.max(-half * 1.05, Math.min(half * 1.05, lib[base + t * 12 + lead] / 1000));
      var X = x0 + t * w / n, Y = y0 + h / 2 - v * h / mvRange;
      t ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
    }
    ctx.stroke();
  }

  function drawECG(r) {
    var cv = document.getElementById("ecg"), ctx = cv.getContext("2d");
    var leads = r.m === "I" ? [0] : LEADS.map(function (_, j) { return j; }), n = leads.length;
    var narrow = cv.clientWidth > 0 && cv.clientWidth < 560;
    var cols = n > 1 && !narrow ? 2 : 1, rows = Math.ceil(n / cols);
    var W = cv.width, rowH = n === 1 ? 300 : narrow ? 170 : 125, padL = 44, gap = 16;
    cv.height = rows * rowH + 30;
    var H = cv.height, colW = (W - padL * cols - gap * (cols - 1)) / cols;
    var ink = Demo.cssVar("--ink"), grid = Demo.cssVar("--line"), muted = Demo.cssVar("--ink-3");
    ctx.clearRect(0, 0, W, H);
    leads.forEach(function (li, j) {
      var col = Math.floor(j / rows), row = j % rows;
      var x0 = padL + col * (colW + padL + gap), y0 = row * rowH + 6, h = rowH - 12;
      ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.beginPath();
      for (var s = 0; s <= 50; s++) { var gx = x0 + s * colW / 50; ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + h); }
      for (var mv = -1.5; mv <= 1.5001; mv += 0.5) { var gy = y0 + h / 2 - mv * h / 3; ctx.moveTo(x0, gy); ctx.lineTo(x0 + colW, gy); }
      ctx.stroke();
      ctx.strokeStyle = ink; ctx.lineWidth = 1.6; trace(ctx, r.i, li, x0, y0, colW, h, T, 3);
      ctx.fillStyle = muted; ctx.font = "600 20px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(LEADS[li], x0 - 8, y0 + h / 2 + 7);
    });
    ctx.fillStyle = muted; ctx.font = "16px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText("grid: 0.2 s × 0.5 mV" + (r.m === "I" ? " · only Lead I is given to the encoder" : ""), padL, H - 8);
    document.getElementById("ecg-title").textContent = r.m === "I" ? "Query ECG, Lead I only (smartwatch view)" : "Query ECG, 10 s at 100 Hz";
    document.getElementById("cap").textContent = "PTB-XL ecg_id " + meta.library.ecg_id[r.i] + " · cardiologist superclass: " +
      meta.library_names[r.i];
  }

  function renderResults(r) {
    var qk = meta.library.cls[r.i], same = 0, ol = document.getElementById("nn");
    ol.innerHTML = "";
    r.nn.forEach(function (n, rank) {
      var k = meta.library.cls[n[0]], li = document.createElement("li");
      if (k === qk) { same++; li.className = "same"; }
      li.innerHTML = '<button type="button" title="Search from this ECG"><span class="rk">' + (rank + 1) + "</span><span>" + chip(k) +
        " ecg " + meta.library.ecg_id[n[0]] + '</span><span class="sim">' + n[1].toFixed(3) + "</span><canvas width='600' height='68'></canvas></button>";
      li.querySelector("button").addEventListener("click", function () { sel.value = n[0]; run(); });
      ol.append(li);
      var cv = li.querySelector("canvas"), ctx = cv.getContext("2d");
      ctx.strokeStyle = Demo.cssVar("--ink-2"); ctx.lineWidth = 1.5;
      trace(ctx, n[0], r.m === "I" ? 0 : 1, 0, 0, cv.width, cv.height, 500, 3); // first 5 s
    });
    var v = document.getElementById("verdict");
    v.className = "verdict" + (same >= 3 ? " alert" : "");
    v.innerHTML = '<div class="query">Query: ' + chip(qk) + " " + NAMES[CLASSES[qk]] + "</div><b>" + same + " of 5 share its diagnosis</b>" +
      (r.m === "I" ? "Searched with Lead I only, against the library's Lead I embeddings." : "Searched with all 12 leads.");
    var s = meta.stats;
    document.getElementById("stat").textContent = "Across all 336 library ECGs, on average " + s.same_class_in_top5_12lead.toFixed(2) +
      " of the 5 nearest share the query's superclass with 12 leads and " + s.same_class_in_top5_leadI.toFixed(2) +
      " with Lead I only; picking 5 at random gives " + s.same_class_in_top5_chance.toFixed(2) + ".";
  }

  function run() {
    busy = busy.then(async function () {
      var i = +sel.value, m = mode();
      try {
        st.set("Embedding the ECG on this device…", null);
        var t0 = performance.now();
        var q = await embed(i, m), nn = search(q, i, m);
        var ms = Math.round(performance.now() - t0);
        last = { i: i, m: m, nn: nn };
        renderResults(last); drawMap(last); drawECG(last);
        st.set("Embedded and searched on this device in " + ms + " ms (7 windows × 12 × 250 samples → 256 numbers).", null);
      } catch (e) { console.error(e); st.set(e.message, null, true); }
    });
    return busy;
  }

  function f32(u8) { return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4); }

  async function init() {
    try {
      st.set("Downloading model settings and library index…", null);
      var res = await Promise.all([fetch("models/config.json").then(function (r) { return r.json(); }),
                                   fetch("data/library.json").then(function (r) { return r.json(); })]);
      cfg = res[0]; meta = res[1]; N = meta.library.ecg_id.length;
      meta.library_names = meta.library.cls.map(function (k) { return CLASSES[k] + " (" + NAMES[CLASSES[k]] + ")"; });
      var lg = document.getElementById("legend");
      lg.innerHTML = CLASSES.map(function (c, k) { return "<span><i style='background:" + COLOR[k] + "'></i>" + c + " · " + NAMES[c] + "</span>"; }).join("") +
        "<span><i style='background:" + GREY + "'></i>2+ superclasses or none</span>";
      var groups = CLASSES.map(function (c) { var g = document.createElement("optgroup"); g.label = c + " · " + NAMES[c]; sel.append(g); return g; });
      meta.library.ecg_id.forEach(function (id, i) {
        var o = document.createElement("option"); o.value = i; o.textContent = CLASSES[meta.library.cls[i]] + " · ecg " + id;
        groups[meta.library.cls[i]].append(o);
      });
      drawMap(null);

      var got = { m: 0, l: 0 }, tot = { m: 1.6, l: 8.1 };
      function prog() { st.set("Downloading the encoder (1.6 MB) and 336 ECGs (8.1 MB)… " + Math.round(100 * (got.m + got.l) / (tot.m + tot.l)) + "%", (got.m + got.l) / (tot.m + tot.l)); }
      var dl = await Promise.all([
        Demo.loadSession("models/encoder.onnx", function (f) { got.m = f * tot.m; prog(); }),
        Demo.fetchBytes("data/library_uV_int16.bin", function (f) { got.l = f * tot.l; prog(); }),
        Demo.fetchBytes("data/emb_12lead.bin"), Demo.fetchBytes("data/emb_leadI.bin")]);
      sess = dl[0]; lib = new Int16Array(dl[1].buffer, dl[1].byteOffset, dl[1].byteLength / 2);
      embs["12"] = f32(dl[2]); embs.I = f32(dl[3]);

      var start = meta.library.cls.indexOf(1);   // first MI record
      sel.value = start >= 0 ? start : 0;
      sel.addEventListener("change", run);
      document.getElementById("rand").addEventListener("click", function () { sel.value = Math.floor(Math.random() * N); run(); });
      document.querySelectorAll('input[name="mode"]').forEach(function (i) { i.addEventListener("change", run); });
      var map = document.getElementById("map");
      map.addEventListener("click", function (ev) {
        var b = map.getBoundingClientRect(), x = (ev.clientX - b.left) * map.width / b.width, y = (ev.clientY - b.top) * map.height / b.height;
        var best = -1, bd = Infinity;
        mapPts.forEach(function (p, i) { var d = (p[0] - x) * (p[0] - x) + (p[1] - y) * (p[1] - y); if (d < bd) { bd = d; best = i; } });
        if (best >= 0 && bd < 40 * 40) { sel.value = best; run(); }
      });
      document.addEventListener("themechange", function () { if (last) { drawMap(last); drawECG(last); renderResults(last); } });
      var rt; addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(function () { if (last) drawECG(last); }, 150); });
      await run();
    } catch (e) { console.error(e); st.set(e.message, null, true); }
  }

  // Parity hook (demos/VERIFY.md): the shipped library embeddings were computed in PyTorch, so the browser's live
  // embeddings are compared with them for every library ECG and both lead settings.
  window.__demo = {
    parity: async function () {
      await busy; var out = {};
      for (var m of ["12", "I"]) {
        var minCos = 1, maxAbs = 0, worst = -1, same = 0;
        for (var i = 0; i < N; i++) {
          var e = await embed(i, m), c = cosine(e, embs[m], i);
          search(e, i, m).forEach(function (n) { if (meta.library.cls[n[0]] === meta.library.cls[i]) same++; });
          for (var d = 0; d < D; d++) maxAbs = Math.max(maxAbs, Math.abs(e[d] - embs[m][i * D + d]));
          if (c < minCos) { minCos = c; worst = meta.library.ecg_id[i]; }
        }
        out[m] = { n: N, min_cosine: minCos, worst_ecg_id: worst, max_abs_diff: maxAbs, same_class_in_top5_mean: same / N };
      }
      return out;
    },
    embed: async function (i, m) { return Array.from(await embed(i, m || "12")); },
  };
  init();
})();
