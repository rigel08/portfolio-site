(function () {
  "use strict";
  Demo.chrome({ repo: "https://github.com/rigel08/xray-safety-audit",
    footer: "Data: PneumoniaMNIST and ChestMNIST (NIH ChestX-ray14), MedMNIST v2, CC BY 4.0.",
    privacy: "Your X-ray stays in your browser: the model runs on this device and nothing you choose or upload is sent anywhere. Even so, do not upload images of real patients." });

  var S = 128, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
  var cfg, shift, examples, sessP, busy = Promise.resolve();
  var st = Demo.status(document.getElementById("load")), sel = document.getElementById("example");

  function session() {
    if (!sessP) sessP = Demo.loadSession("models/ensemble5_int8.onnx", function (f) {
      st.set("Downloading 5 models (56 MB, once)… " + Math.round(f * 100) + "%", f);
    });
    return sessP;
  }
  function lse(a) { var m = Math.max.apply(null, a); return m + Math.log(a.reduce(function (s, v) { return s + Math.exp(v - m); }, 0)); }
  function softplus(z) { return Math.max(z, 0) + Math.log1p(Math.exp(-Math.abs(z))); }
  function entropy(p) { p = Math.min(Math.max(p, 1e-12), 1 - 1e-12); return -(p * Math.log(p) + (1 - p) * Math.log(1 - p)); }

  async function assess(g, wideMask) {
    var sess = await session(), n = S * S, x = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) for (var c = 0; c < 3; c++) x[c * n + i] = (g[i] / 255 - MEAN[c]) / STD[c];
    var o = await sess.run({ x: new ort.Tensor("float32", x, [1, 3, S, S]) });
    var L = o.member_logits.data, M = o.member_logits.dims[1], z = [];
    for (var m = 0; m < M; m++) z.push(L[m * 2 + 1] - L[m * 2]);
    // log-odds of the members' average probability (log-sum-exp, as in src/uncertainty.py)
    var pooled = lse(z.map(function (v) { return -softplus(-v); })) - lse(z.map(function (v) { return -softplus(v); }));
    var meanP = z.reduce(function (s, v) { return s + Demo.sigmoid(v); }, 0) / M;
    var ent = entropy(meanP);
    // Mahalanobis distance of the baseline model's 512-d features to the nearest class mean
    var f = o.features.data, D = f.length, best = Infinity;
    for (var k = 0; k < cfg.n_means; k++) {
      var d = new Float64Array(D), P = shift.subarray(cfg.n_means * D), mu = shift.subarray(k * D, (k + 1) * D), q = 0;
      for (i = 0; i < D; i++) d[i] = f[i] - mu[i];
      for (i = 0; i < D; i++) { var row = 0, off = i * D; for (var j = 0; j < D; j++) row += P[off + j] * d[j]; q += d[i] * row; }
      best = Math.min(best, q);
    }
    var cam = gradcam(o.fmaps.data, o.fmaps.dims);
    var share = null;
    if (wideMask) {
      var tot = 0, out = 0;
      for (i = 0; i < n; i++) { tot += cam[i]; if (!wideMask[i]) out += cam[i]; }
      share = tot > 0 ? out / tot : null;
    }
    var flagged = pooled >= cfg.threshold_log_odds, shiftWarn = best > cfg.shift_cutoff, reasons = [];
    if (ent > cfg.referral_entropy_cutoff) reasons.push("the ensemble is uncertain about this image");
    if (shiftWarn) reasons.push("the image looks unlike the training hospital");
    return { prob: Demo.sigmoid(pooled), pooled: pooled, flag: flagged, calibrated: Demo.sigmoid(pooled / cfg.temperature),
             calibrationApplies: !shiftWarn, entropy: ent, shift: best, shiftWarn: shiftWarn, reasons: reasons,
             refer: reasons.length > 0, cam: cam, share: share, members: z.map(Demo.sigmoid) };
  }
  /* Closed-form Grad-CAM per member (weights = w_pneumonia - w_normal), clamp, bilinear upsample,
     scale each map to sum 1, average over members: as in src/gradcam.py */
  function gradcam(F, dims) {
    var M = dims[1], C = dims[2], h = dims[3], w = dims[4], hw = h * w, total = new Float32Array(S * S);
    for (var m = 0; m < M; m++) {
      var small = new Float32Array(hw), base = m * C * hw, wm = cfg.cam_w[m];
      for (var c = 0; c < C; c++) for (var i = 0; i < hw; i++) small[i] += wm[c] * F[base + c * hw + i];
      for (i = 0; i < hw; i++) small[i] = Math.max(0, small[i]);
      var up = new Float32Array(S * S), sum = 0;
      for (var y = 0; y < S; y++) {
        var fy = Math.max(0, (y + 0.5) * h / S - 0.5), y0 = Math.min(Math.floor(fy), h - 1), y1 = Math.min(y0 + 1, h - 1), wy = fy - y0;
        for (var x = 0; x < S; x++) {
          var fx = Math.max(0, (x + 0.5) * w / S - 0.5), x0 = Math.min(Math.floor(fx), w - 1), x1 = Math.min(x0 + 1, w - 1), wx = fx - x0;
          var v = (small[y0 * w + x0] * (1 - wx) + small[y0 * w + x1] * wx) * (1 - wy) + (small[y1 * w + x0] * (1 - wx) + small[y1 * w + x1] * wx) * wy;
          up[y * S + x] = v; sum += v;
        }
      }
      sum = Math.max(sum, 1e-12);
      for (i = 0; i < S * S; i++) total[i] += up[i] / sum / M;
    }
    return total;
  }
  var INFERNO = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
  function inferno(t) {
    var p = Math.max(0, Math.min(1, t)) * (INFERNO.length - 1), i = Math.min(Math.floor(p), INFERNO.length - 2), f = p - i;
    return INFERNO[i].map(function (a, k) { return a + (INFERNO[i + 1][k] - a) * f; });
  }
  function draw(g, cam, wide) {
    var Z = 384, sc = Z / S;
    var small = document.createElement("canvas"); small.width = small.height = S;
    var sctx = small.getContext("2d"), im = sctx.createImageData(S, S);
    for (var i = 0; i < S * S; i++) { im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = g[i]; im.data[i * 4 + 3] = 255; }
    sctx.putImageData(im, 0, 0);
    var seen = document.getElementById("seen").getContext("2d");
    seen.imageSmoothingEnabled = true; seen.drawImage(small, 0, 0, Z, Z);
    var mx = 0; for (i = 0; i < cam.length; i++) mx = Math.max(mx, cam[i]);
    var ov = sctx.createImageData(S, S);
    for (i = 0; i < S * S; i++) {
      var s = mx > 0 ? cam[i] / mx : 0, a = 0.6 * s, col = inferno(s);
      for (var c = 0; c < 3; c++) ov.data[i * 4 + c] = g[i] * (1 - a) + col[c] * a;
      ov.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(ov, 0, 0);
    var ctx = document.getElementById("cam").getContext("2d");
    ctx.imageSmoothingEnabled = true; ctx.drawImage(small, 0, 0, Z, Z);
    if (wide) { // outline of the widened lung mask
      ctx.fillStyle = "rgb(60,220,160)";
      for (var y = 0; y < S; y++) for (var x = 0; x < S; x++) {
        if (!wide[y * S + x]) continue;
        var edge = y === 0 || x === 0 || y === S - 1 || x === S - 1 || !wide[(y - 1) * S + x] || !wide[(y + 1) * S + x] || !wide[y * S + x - 1] || !wide[y * S + x + 1];
        if (edge) ctx.fillRect(x * sc, y * sc, sc, sc);
      }
    }
  }
  function show(r, truth) {
    var v = document.getElementById("verdict");
    v.className = "verdict" + (r.flag ? " alert" : "");
    v.innerHTML = "<b>Model says: " + (r.flag ? "pneumonia suspected" : "not flagged") + "</b>" +
      (r.refer ? "Refer to a radiologist: " + r.reasons.join("; ") + "." : "No referral rule fired.");
    var thrP = Demo.sigmoid(cfg.threshold_log_odds), rows = [
      ["Probability of pneumonia (ensemble)", r.prob.toFixed(3) + " <span class='cap'>flag at ≥ " + thrP.toFixed(3) + "</span>"],
      ["Calibrated probability", r.calibrationApplies ? r.calibrated.toFixed(3) : "<span class='cap'>not meaningful: unfamiliar image</span>"],
      ["Uncertainty (entropy, 0 to 0.693)", r.entropy.toFixed(3) + " <span class='cap'>refer above " + cfg.referral_entropy_cutoff.toFixed(3) + "</span>"],
      ["New-source score (Mahalanobis)", Math.round(r.shift) + " <span class='cap'>warn above " + Math.round(cfg.shift_cutoff) + "</span>"],
      ["Five members say", r.members.map(function (p) { return p.toFixed(2); }).join(" · ")]];
    if (truth) rows.push(["Dataset label", truth.label + (r.flag === (truth.label === "pneumonia") ? " (agrees)" : " <b>(disagrees)</b>")]);
    document.getElementById("table").innerHTML = rows.map(function (x) { return "<tr><td>" + x[0] + "</td><td>" + x[1] + "</td></tr>"; }).join("");
    var flags = [
      ["Ensemble uncertainty", r.entropy > cfg.referral_entropy_cutoff],
      ["Image looks unlike the training hospital", r.shiftWarn]];
    var att;
    if (r.share === null && !truth) att = ["Attention check: not run (no lung segmenter in this browser demo)", false];
    else if (r.share === null) att = ["Attention check: " + (truth.mask ? "Grad-CAM found no positive evidence to locate" : "lung mask failed its quality rule, not checked"), false];
    else att = [(r.share > cfg.attention_cutoff ? "Attention on non-lung region: " : "Attention check clear: ") + Math.round(100 * r.share) + "% of the Grad-CAM map is outside the lungs (flag above " + Math.round(100 * cfg.attention_cutoff) + "%)", r.share > cfg.attention_cutoff];
    flags.push(att);
    document.getElementById("flags").innerHTML = flags.map(function (f) { return "<li class='" + (f[1] ? "on" : "") + "'>" + f[0] + (f[1] || f === att ? "" : ": no") + "</li>"; }).join("");
  }
  async function greyFromSrc(src, crop) {
    var img = await Demo.loadImage(src), c = document.createElement("canvas"); c.width = c.height = S;
    var ctx = c.getContext("2d", { willReadFrequently: true }), side = Math.min(img.naturalWidth, img.naturalHeight);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, Math.floor((img.naturalWidth - side) / 2), Math.floor((img.naturalHeight - side) / 2), side, side, 0, 0, S, S);
    var d = ctx.getImageData(0, 0, S, S).data, g = new Uint8Array(S * S);
    for (var i = 0; i < S * S; i++) g[i] = Math.round((d[i * 4] * 299 + d[i * 4 + 1] * 587 + d[i * 4 + 2] * 114) / 1000);
    return g;
  }
  async function exampleData(e) {
    var g = await greyFromSrc("examples/" + e.id + ".png"), wide = null;
    if (e.mask) { var mg = await greyFromSrc("examples/" + e.id + "_lungs.png"); wide = new Uint8Array(S * S); for (var i = 0; i < S * S; i++) wide[i] = mg[i] > 127 ? 1 : 0; }
    return { g: g, wide: wide };
  }
  function analyse(getData, truth) {
    busy = busy.then(async function () {
      try {
        st.set(sessP ? "Running 5 models…" : "Downloading the models…", null);
        await session(); st.set("Running 5 models…", null);
        var d = await getData(), t0 = performance.now(), r = await assess(d.g, d.wide);
        draw(d.g, r.cam, d.wide); show(r, truth);
        st.set("5 models ran on this device in " + Math.round(performance.now() - t0) + " ms.", null);
      } catch (e) { console.error(e); st.set(e.message, null, true); }
    });
    return busy;
  }
  async function init() {
    try {
      var res = await Promise.all([fetch("models/config.json").then(function (r) { return r.json(); }),
        fetch("examples/examples.json").then(function (r) { return r.json(); }),
        Demo.fetchBytes("models/shift.f32")]);
      cfg = res[0]; examples = res[1]; shift = new Float32Array(res[2].buffer);
      examples.forEach(function (e, i) {
        var o = document.createElement("option"); o.value = i;
        o.textContent = e.site + " · labelled " + e.label + " · #" + e.index; sel.append(o);
      });
      sel.addEventListener("change", function () { var e = examples[sel.value]; analyse(function () { return exampleData(e); }, e); });
      document.getElementById("file").addEventListener("change", function (ev) {
        var f = ev.target.files[0]; if (!f) return;
        if (f.size > 20 * 1048576) { st.set("That file is larger than 20 MB.", null, true); return; }
        analyse(async function () { return { g: await greyFromSrc(f), wide: null }; }, null);
      });
      var first = examples.findIndex(function (e) { return e.site.indexOf("Other") === 0; });
      sel.value = first; sel.dispatchEvent(new Event("change"));
    } catch (e) { console.error(e); st.set(e.message, null, true); }
  }
  window.__demo = {
    parity: async function () {
      await busy; var ref = await (await fetch("../parity/secondsite_pytorch.json")).json(), out = {};
      for (var e of examples) {
        var d = await exampleData(e), r = await assess(d.g, d.wide), p = ref[e.id];
        out[e.id] = { prob: [r.prob, p.prob], entropy: [r.entropy, p.entropy], shift: [r.shift, p.shift], share: [r.share, p.outside_share],
                      flagSame: r.flag === p.flag, referSame: r.refer === p.refer };
      }
      return out;
    },
  };
  init();
})();
