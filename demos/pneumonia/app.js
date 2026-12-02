(function () {
  "use strict";
  Demo.chrome({ repo: "https://github.com/rigel08/pneumonia-xray-classifier",
    footer: "Data: PneumoniaMNIST (MedMNIST v2, CC BY 4.0; Yang et al. 2023, Kermany et al. 2018).",
    privacy: "Your X-ray stays in your browser: the model runs on this device and nothing you choose or upload is sent anywhere. Even so, do not upload images of real patients." });

  var S = 224, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  var EX = ["pneumonia_caught_test102", "pneumonia_MISSED_test88", "normal_cleared_test222", "normal_FALSE_ALARM_test9"];
  var cfg, sessP, grey = null, label = "", busy = Promise.resolve();
  var st = Demo.status(document.getElementById("load")), sel = document.getElementById("example");

  function session() {
    if (!sessP) sessP = Demo.loadSession("models/resnet18_fp16.onnx", function (f) {
      st.set("Downloading the model (22 MB, once)… " + Math.round(f * 100) + "%", f);
    });
    return sessP;
  }
  function maskFor(kind) {
    var m = new Uint8Array(S * S), b = cfg.border;
    if (kind === "border") { for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) m[y * S + x] = (y < b || y >= S - b || x < b || x >= S - b) ? 1 : 0; }
    if (kind === "centre") {
      var area = S * S - (S - 2 * b) * (S - 2 * b), side = Math.round(Math.sqrt(area)), s0 = Math.floor((S - side) / 2);
      for (y = s0; y < s0 + side; y++) for (x = s0; x < s0 + side; x++) m[y * S + x] = 1;
    }
    return m;
  }
  /* grey: Uint8 (S*S) luminance -> (1,3,S,S) normalised, masked pixels set to 0 (the ImageNet mean) */
  function tensor(g, mask) {
    var n = S * S, x = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) for (var c = 0; c < 3; c++) x[c * n + i] = mask[i] ? 0 : (g[i] / 255 - MEAN[c]) / STD[c];
    return x;
  }
  /* Grad-CAM for a single linear output after global average pooling: d logit / d A_c = w_c / 49,
     so cam = relu(sum_c w_c/49 * A_c), bilinearly upsampled (align_corners=False) and min-max scaled. */
  function gradcam(A, dims) {
    var C = dims[1], h = dims[2], w = dims[3], n = h * w, small = new Float32Array(n);
    for (var c = 0; c < C; c++) { var wc = cfg.fc_w[c] / n; for (var i = 0; i < n; i++) small[i] += wc * A[c * n + i]; }
    for (i = 0; i < n; i++) small[i] = Math.max(0, small[i]);
    var out = new Float32Array(S * S), mn = Infinity, mx = -Infinity;
    for (var y = 0; y < S; y++) {
      var fy = Math.max(0, (y + 0.5) * h / S - 0.5), y0 = Math.min(Math.floor(fy), h - 1), y1 = Math.min(y0 + 1, h - 1), wy = fy - y0;
      for (var x = 0; x < S; x++) {
        var fx = Math.max(0, (x + 0.5) * w / S - 0.5), x0 = Math.min(Math.floor(fx), w - 1), x1 = Math.min(x0 + 1, w - 1), wx = fx - x0;
        var v = (small[y0 * w + x0] * (1 - wx) + small[y0 * w + x1] * wx) * (1 - wy) + (small[y1 * w + x0] * (1 - wx) + small[y1 * w + x1] * wx) * wy;
        out[y * S + x] = v; if (v < mn) mn = v; if (v > mx) mx = v;
      }
    }
    for (i = 0; i < out.length; i++) out[i] = (out[i] - mn) / (mx - mn + 1e-8);
    return out;
  }
  async function infer(g, kind) {
    var sess = await session(), mask = maskFor(kind);
    var o = await sess.run({ x: new ort.Tensor("float32", tensor(g, mask), [1, 3, S, S]) });
    return { prob: Demo.sigmoid(o.logit.data[0]), cam: gradcam(o.layer4.data, o.layer4.dims), mask: mask };
  }
  function jet(v) { // matplotlib "jet"
    function f(x) { return Math.max(0, Math.min(1, x)); }
    return [f(1.5 - Math.abs(4 * v - 3)), f(1.5 - Math.abs(4 * v - 2)), f(1.5 - Math.abs(4 * v - 1))];
  }
  function draw(g, r) {
    var seen = document.getElementById("seen").getContext("2d"), cam = document.getElementById("cam").getContext("2d");
    var a = seen.createImageData(S, S), b = cam.createImageData(S, S), MC = [124, 116, 104];
    for (var i = 0; i < S * S; i++) {
      var q = g[i];
      for (var c = 0; c < 3; c++) {
        a.data[i * 4 + c] = r.mask[i] ? MC[c] : q;
        var col = jet(r.cam[i]);
        b.data[i * 4 + c] = 255 * (0.6 * (r.mask[i] ? MC[c] : q) / 255 + 0.4 * col[c]);
      }
      a.data[i * 4 + 3] = b.data[i * 4 + 3] = 255;
    }
    seen.putImageData(a, 0, 0); cam.putImageData(b, 0, 0);
  }
  function kind() { return document.querySelector('input[name="mask"]:checked').value; }

  function run() {
    busy = busy.then(async function () {
      if (!grey) return;
      try {
        st.set(sessP ? "Running the model…" : "Downloading the model…", null);
        await session(); st.set("Running the model…", null);
        var t0 = performance.now(), k = kind();
        var r = await infer(grey, k), base = k === "none" ? r : await infer(grey, "none");
        draw(grey, r);
        var flag = r.prob >= cfg.threshold, v = document.getElementById("verdict");
        v.className = "verdict" + (flag ? " alert" : "");
        v.innerHTML = "<b>" + (flag ? "Flag for review: pneumonia suspected" : "No pneumonia flagged") + "</b>" + label;
        var rows = [["Pneumonia score" + (k === "none" ? "" : " (" + k + " greyed)"), r.prob.toFixed(3)],
                    ["Flag threshold", cfg.threshold.toFixed(3)]];
        if (k !== "none") rows.push(["Score on the original image", base.prob.toFixed(3) + (base.prob >= cfg.threshold ? " (flagged)" : " (not flagged)")]);
        if (k !== "none" && (base.prob >= cfg.threshold) !== flag) rows.push(["Decision changed?", "Yes: hiding the " + k + " flipped it"]);
        else if (k !== "none") rows.push(["Decision changed?", "No"]);
        document.getElementById("table").innerHTML = rows.map(function (x) { return "<tr><td>" + x[0] + "</td><td>" + x[1] + "</td></tr>"; }).join("");
        st.set("Ran on this device in " + Math.round(performance.now() - t0) + " ms.", null);
      } catch (e) { console.error(e); st.set(e.message, null, true); }
    });
    return busy;
  }
  async function loadGrey(src) {
    var img = await Demo.loadImage(src), c = document.createElement("canvas");
    c.width = c.height = S;
    var ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, S, S); // the Python demo also stretches to 224 x 224
    var d = ctx.getImageData(0, 0, S, S).data, g = new Uint8Array(S * S);
    for (var i = 0; i < S * S; i++) g[i] = Math.round((d[i * 4] * 299 + d[i * 4 + 1] * 587 + d[i * 4 + 2] * 114) / 1000); // PIL "L"
    return g;
  }
  function describe(id) {
    var truth = id.indexOf("pneumonia") === 0 ? "pneumonia" : "normal";
    var what = { caught: "the model catches it", MISSED: "the model misses it", cleared: "the model clears it", FALSE_ALARM: "the model raises a false alarm" };
    var key = Object.keys(what).find(function (k) { return id.indexOf(k) >= 0; });
    return "Dataset label: <b style='display:inline;font-size:inherit'>" + truth + "</b>; on the original image " + what[key] + ".";
  }
  async function init() {
    try {
      cfg = await (await fetch("models/config.json")).json();
      document.getElementById("thr").textContent = cfg.threshold.toFixed(3);
      EX.forEach(function (id) { var o = document.createElement("option"); o.value = id; o.textContent = id.replace(/_/g, " "); sel.append(o); });
      sel.addEventListener("change", async function () { grey = await loadGrey("examples/" + sel.value + ".png"); label = describe(sel.value); run(); });
      document.getElementById("file").addEventListener("change", async function (e) {
        var f = e.target.files[0]; if (!f) return;
        if (f.size > 20 * 1048576) { st.set("That file is larger than 20 MB.", null, true); return; }
        try { grey = await loadGrey(f); label = "Your image (stays on this device)."; run(); } catch (err) { st.set(err.message, null, true); }
      });
      document.querySelectorAll('input[name="mask"]').forEach(function (i) { i.addEventListener("change", run); });
      sel.value = EX[1];
      grey = await loadGrey("examples/" + sel.value + ".png"); label = describe(sel.value);
      await run();
    } catch (e) { console.error(e); st.set(e.message, null, true); }
  }
  window.__demo = {
    parity: async function () {
      await busy; var ref = await (await fetch("../parity/pneumonia_pytorch.json")).json(), out = {};
      for (var id of EX) {
        var g = await loadGrey("examples/" + id + ".png"), r = await infer(g, "none");
        var rb = await infer(g, "border"), rc = await infer(g, "centre"), mx = 0;
        for (var i = 0; i < S * S; i++) mx = Math.max(mx, Math.abs(r.cam[i] - ref[id].cam[Math.floor(i / S)][i % S]));
        out[id] = { prob: [r.prob, ref[id].prob], border: [rb.prob, ref[id].prob_border_grey], centre: [rc.prob, ref[id].prob_centre_grey], camMaxAbs: mx };
      }
      return out;
    },
  };
  init();
})();
