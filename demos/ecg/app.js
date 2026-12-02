(function () {
  "use strict";
  Demo.chrome({ repo: "https://github.com/rigel08/ecg-wearable-diagnosis",
    footer: "Data: PTB-XL (Wagner et al. 2020, CC BY 4.0), test fold 10 records." });

  var CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"];
  var NAMES = { NORM: "Normal ECG", MI: "Myocardial infarction", STTC: "ST/T change",
                CD: "Conduction disturbance", HYP: "Hypertrophy" };
  var ALL = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  var T = 1000, WIN = 250, FS = 100;
  var cfg, examples, sessions = {}, last = null, busy = Promise.resolve();
  var st = Demo.status(document.getElementById("load"));
  var sel = document.getElementById("example");

  var LABEL = { "12": "12-lead", "2": "2-lead", "1-leadI": "Lead I" };
  function mode() { return document.querySelector('input[name="mode"]:checked').value; }

  async function session(key) {
    if (!sessions[key]) {
      sessions[key] = Demo.loadSession("models/ecg_" + key + ".onnx", function (f) {
        st.set("Downloading the " + LABEL[key] + " model… " + Math.round(f * 100) + "%", f);
      });
    }
    return sessions[key];
  }

  /* x: Float32Array(T*12) row-major (time, lead) in mV -> normalised (n_leads, T) */
  function prepare(x, c) {
    var n = c.lead_idx.length, out = new Float32Array(n * T);
    for (var j = 0; j < n; j++) {
      var li = c.lead_idx[j], m = c.mean[li], s = c.std[li]; // mean/std are stored for all 12 leads
      for (var t = 0; t < T; t++) out[j * T + t] = (x[t * 12 + li] - m) / s;
    }
    return out;
  }

  async function predict(key, exIndex) {
    var c = cfg[key], sess = await session(key), n = c.lead_idx.length;
    var x = examples[exIndex].flat, xn = prepare(x, c);
    // seven overlapping 2.5 s windows, logits averaged (the evaluation protocol)
    var starts = [0, 125, 250, 375, 500, 625, 750], wins = new Float32Array(starts.length * n * WIN);
    starts.forEach(function (s, w) {
      for (var j = 0; j < n; j++) wins.set(xn.subarray(j * T + s, j * T + s + WIN), (w * n + j) * WIN);
    });
    var out = await sess.run({ x: new ort.Tensor("float32", wins, [starts.length, n, WIN]) });
    var lg = out.logits.data, p = [];
    for (var k = 0; k < 5; k++) {
      var z = 0;
      for (var w = 0; w < starts.length; w++) z += lg[w * 5 + k];
      p.push(Demo.sigmoid(z / starts.length / c.temperature));
    }
    var top = p.indexOf(Math.max.apply(null, p));
    var full = await sess.run({ x: new ort.Tensor("float32", xn, [1, n, T]) });
    return { p: p, top: top, cam: gradcam(full.features.data, full.features.dims[2], c.head, top), key: key };
  }

  /* 1D Grad-CAM. The head is ConcatPool(mean, max) -> BN -> Linear -> ReLU -> BN -> Linear, so the
     gradient of class k w.r.t. the pooled vector is closed-form; Grad-CAM's channel weight is the
     time-average of dlogit/dF, which is (d_mean + d_max) / T for each channel. */
  function gradcam(F, L, h, k) {
    var C = h.s1.length / 2, v = new Float32Array(2 * C), c, t, i;
    for (c = 0; c < C; c++) {
      var sum = 0, mx = -Infinity;
      for (t = 0; t < L; t++) { var f = F[c * L + t]; sum += f; if (f > mx) mx = f; }
      v[c] = sum / L; v[C + c] = mx;
    }
    var H = h.b1.length, hid = new Float32Array(H);
    for (i = 0; i < H; i++) {
      var a = h.b1[i], row = h.W1[i];
      for (c = 0; c < 2 * C; c++) a += row[c] * (h.s1[c] * v[c] + h.o1[c]);
      hid[i] = a;
    }
    var dh = new Float32Array(H);
    for (i = 0; i < H; i++) dh[i] = hid[i] > 0 ? h.W2[k][i] * h.s2[i] : 0;
    var alpha = new Float32Array(C);
    for (c = 0; c < C; c++) {
      var g0 = 0, g1 = 0;
      for (i = 0; i < H; i++) { g0 += h.W1[i][c] * dh[i]; g1 += h.W1[i][C + c] * dh[i]; }
      alpha[c] = (h.s1[c] * g0 + h.s1[C + c] * g1) / L;
    }
    var cam = new Float32Array(L), mxc = 0;
    for (t = 0; t < L; t++) {
      var s = 0;
      for (c = 0; c < C; c++) s += alpha[c] * F[c * L + t];
      cam[t] = Math.max(s, 0); if (cam[t] > mxc) mxc = cam[t];
    }
    if (mxc > 0) for (t = 0; t < L; t++) cam[t] /= mxc;
    return cam;
  }

  function renderProbs(r) {
    var c = cfg[r.key], box = document.getElementById("probs");
    box.innerHTML = "";
    var flagged = [];
    CLASSES.forEach(function (name, i) {
      var on = r.p[i] >= c.thresholds[i];
      if (on) flagged.push(name);
      var d = document.createElement("div");
      d.className = "prob" + (on ? " flag" : "");
      d.innerHTML = '<span class="name"><b>' + name + "</b> " + NAMES[name] + '</span><span class="val">' +
        (100 * r.p[i]).toFixed(1) + '%</span><div class="track"><div class="fill" style="width:' +
        (100 * r.p[i]).toFixed(1) + '%"></div><div class="tick" style="left:calc(' + (100 * c.thresholds[i]).toFixed(1) +
        '% - 1px)" title="threshold ' + c.thresholds[i].toFixed(2) + '"></div></div>';
      box.append(d);
    });
    var v = document.getElementById("verdict");
    v.className = "verdict" + (flagged.length ? " alert" : "");
    v.innerHTML = "<b>" + (flagged.length ? "Flagged: " + flagged.join(", ") : "Nothing flagged") +
      "</b>Cardiologist labels for this record: <b style='display:inline;font-size:inherit'>" + examples[sel.value].labels + "</b>";
    document.getElementById("auc").textContent = "This " + (r.key === "12" ? "12-lead" : r.key === "2" ? "2-lead" : "Lead I") +
      " model: macro AUROC " + c.auc.toFixed(3) + " on PTB-XL fold 10.";
  }

  function drawECG(r) {
    var cv = document.getElementById("ecg"), ctx = cv.getContext("2d");
    var c = cfg[r.key], n = c.lead_idx.length, x = examples[sel.value].flat;
    var narrow = cv.clientWidth > 0 && cv.clientWidth < 560;  // phones: one column, taller rows
    var cols = n > 1 && !narrow ? 2 : 1, rows = Math.ceil(n / cols);
    var W = cv.width, rowH = n === 1 ? 300 : n === 2 ? 220 : narrow ? 170 : 125, padL = 44, gap = 16;
    cv.height = rows * rowH + 30;
    var H = cv.height, colW = (W - padL * cols - gap * (cols - 1)) / cols;
    var ink = Demo.cssVar("--ink"), grid = Demo.cssVar("--line"), muted = Demo.cssVar("--ink-3");
    ctx.clearRect(0, 0, W, H);
    for (var j = 0; j < n; j++) {
      var col = n > 1 ? Math.floor(j / rows) : 0, row = j % rows;
      var x0 = padL + col * (colW + padL + gap), y0 = row * rowH + 6, h = rowH - 12;
      // Grad-CAM shading
      for (var t = 0; t < T; t++) {
        var a = r.cam[Math.min(r.cam.length - 1, Math.floor(t * r.cam.length / T))];
        if (a > 0.05) { ctx.fillStyle = "rgba(220,38,38," + (0.45 * a).toFixed(3) + ")"; ctx.fillRect(x0 + t * colW / T, y0, colW / T + 0.6, h); }
      }
      // paper grid: 0.2 s and 0.5 mV
      ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.beginPath();
      for (var s = 0; s <= 50; s++) { var gx = x0 + s * colW / 50; ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + h); }
      var mvPx = h / 3.0; // 3 mV across the row
      for (var mv = -1.5; mv <= 1.5001; mv += 0.5) { var gy = y0 + h / 2 - mv * mvPx; ctx.moveTo(x0, gy); ctx.lineTo(x0 + colW, gy); }
      ctx.stroke();
      // signal
      var li = c.lead_idx[j];
      ctx.strokeStyle = ink; ctx.lineWidth = 1.6; ctx.beginPath();
      for (t = 0; t < T; t++) {
        var yv = Math.max(-1.6, Math.min(1.6, x[t * 12 + li]));
        var px = x0 + t * colW / T, py = y0 + h / 2 - yv * mvPx;
        t ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      }
      ctx.stroke();
      ctx.fillStyle = muted; ctx.font = "600 20px system-ui, sans-serif"; ctx.textAlign = "right";
      ctx.fillText(ALL[li], x0 - 8, y0 + h / 2 + 7);
    }
    ctx.fillStyle = muted; ctx.font = "16px system-ui, sans-serif"; ctx.textAlign = "left";
    ctx.fillText("grid: 0.2 s × 0.5 mV", padL, H - 8);
    document.getElementById("cap").textContent = examples[sel.value].report
      ? "Report (PTB-XL): " + examples[sel.value].report + " · Grad-CAM class: " + CLASSES[r.top]
      : "Grad-CAM class: " + CLASSES[r.top];
  }

  function run() {
    busy = busy.then(async function () {
      var key = mode();
      try {
        await session(key); st.set("Running the " + LABEL[key] + " model…", null);
        var t0 = performance.now();
        var r = await predict(key, +sel.value);
        last = r; renderProbs(r); drawECG(r);
        st.set("Ran on this device in " + Math.round(performance.now() - t0) + " ms.", null);
      } catch (e) { console.error(e); st.set(e.message, null, true); }
    });
    return busy;
  }

  async function init() {
    try {
      st.set("Downloading examples and model settings…", null);
      var res = await Promise.all([fetch("models/config.json").then(function (r) { return r.json(); }),
                                   fetch("examples/examples.json").then(function (r) { return r.json(); })]);
      cfg = res[0]; examples = res[1];
      examples.forEach(function (e, i) {
        e.flat = Float32Array.from(e.x.flat());
        var o = document.createElement("option");
        o.value = i; o.textContent = e.id.replace(/_ecg/, " · ecg ") + "  (labels: " + e.labels + ")";
        sel.append(o);
      });
      var mi = examples.findIndex(function (e) { return e.id.indexOf("mi_") === 0; });
      sel.value = mi >= 0 ? mi : 0;
      sel.addEventListener("change", run);
      document.querySelectorAll('input[name="mode"]').forEach(function (i) { i.addEventListener("change", run); });
      document.addEventListener("themechange", function () { if (last) drawECG(last); });
      var rt; addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(function () { if (last) drawECG(last); }, 150); });
      await run();
    } catch (e) { console.error(e); st.set(e.message, null, true); }
  }

  // Hook for the parity check in demos/VERIFY.md: probabilities for every (lead setting, example).
  window.__demo = {
    parity: async function () {
      await busy; var out = {};
      for (var key of ["12", "2", "1-leadI"])
        for (var i = 0; i < examples.length; i++) out[key + "|" + examples[i].id] = (await predict(key, i)).p;
      return out;
    },
    cam: async function (key, i) { return Array.from((await predict(key, i)).cam); },
  };
  init();
})();
