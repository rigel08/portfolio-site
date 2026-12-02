(function () {
  "use strict";
  Demo.chrome({ repo: "https://github.com/rigel08/sepsis-early-warning",
    footer: "Data: PhysioNet/CinC Challenge 2019 (Reyna et al. 2020, ODC-By 1.0). No model runs on this page: it replays saved outputs.",
    privacy: "Nothing is sent anywhere: this page only reads a static file of 40 de-identified, openly licensed ICU stays." });

  var ORDER = ["septic, alerted", "septic, missed", "not septic, false alarm", "not septic, quiet"];
  var FAM = { process: "measurement pattern", values: "physiology", time_admin: "time/admin", demographics: "demographics" };
  var data, stay, timer = null;
  var $ = function (id) { return document.getElementById(id); };
  var hourEl = $("hour"), thrEl = $("thr");

  function site() { return document.querySelector('input[name="site"]:checked').value; }
  function fillKinds() {
    var ks = ORDER.filter(function (k) { return data.stays.some(function (s) { return s.site === site() && s.kind === k; }); });
    $("kind").innerHTML = ks.map(function (k) { return "<option>" + k + "</option>"; }).join("");
    fillStays();
  }
  function fillStays() {
    var ss = data.stays.filter(function (s) { return s.site === site() && s.kind === $("kind").value; });
    $("stay").innerHTML = ss.map(function (s) { return '<option value="' + s.id + '">' + s.id + " (" + s.hour.length + " h)</option>"; }).join("");
    pick();
  }
  function pick() {
    stay = data.stays.find(function (s) { return s.id === $("stay").value; });
    var maxH = stay.hour[stay.hour.length - 1];
    hourEl.max = maxH;
    hourEl.value = Math.min(maxH, stay.onset !== null ? stay.onset : 24);
    render();
  }
  function idxAt(h) { var i = stay.hour.findIndex(function (x) { return x > h; }); return (i < 0 ? stay.hour.length : i) - 1; }

  function render() {
    var thr = +thrEl.value, h = +hourEl.value, i = Math.max(0, idxAt(h));
    $("hour-val").textContent = h + " of " + stay.hour[stay.hour.length - 1];
    $("thr-val").textContent = thr.toFixed(3) + (Math.abs(thr - data.threshold) < 1e-6 ? " (frozen on hospital A validation)" : " (what-if)");
    var on = stay.risk.map(function (r) { return r >= thr; });
    var first = on.indexOf(true), firstH = first >= 0 ? stay.hour[first] : null, lead = null;
    if (stay.onset !== null) {
      var k = Math.min(idxAt(stay.onset), on.length - 1);
      if (k >= 0 && on[k]) { while (k > 0 && on[k - 1]) k--; lead = stay.onset - stay.hour[k]; }
    }
    var now = stay.risk[i], alarm = now >= thr;
    var v = $("verdict");
    v.className = "verdict" + (alarm ? " alert" : "");
    v.innerHTML = "<b>" + (alarm ? "🔔 Alarm at hour " + stay.hour[i] : "No alarm at hour " + stay.hour[i]) + "</b>Risk now " + now.toFixed(3) + ".";
    var rows = [["Sepsis onset", stay.onset !== null ? "hour " + stay.onset : "never septic"],
                ["First alarm (whole stay)", firstH !== null ? "hour " + firstH : "none"]];
    if (lead !== null) rows.push(["Alarm running at onset since", lead + " h before"]);
    else if (stay.onset !== null && firstH !== null) rows.push(["First alarm vs onset", (stay.onset - firstH) + " h before"]);
    rows.push(["Labs drawn this hour", stay.labs[i] === null ? "–" : stay.labs[i]]);
    $("table").innerHTML = rows.map(function (r) { return "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td></tr>"; }).join("");
    $("drivers").innerHTML = "<tr><td><b>Feature</b></td><td><b>Kind</b></td><td><b>Value</b></td><td><b>SHAP</b></td></tr>" +
      stay.drivers[i].map(function (d) {
        return "<tr><td class='mono'>" + d[0] + "</td><td style='text-align:left;font-weight:400'>" + (FAM[d[3]] || d[3]) + "</td><td>" + (d[2] === null ? "–" : d[2]) +
          "</td><td style='color:" + (d[1] > 0 ? "#dc2626" : "var(--accent-ink)") + "'>" + (d[1] > 0 ? "+" : "") + d[1].toFixed(3) + "</td></tr>";
      }).join("");
    $("share").innerHTML = "<b>" + Math.round(100 * stay.process[i]) + "%</b> of this hour's explanation (total |SHAP|) comes from <em>measurement-pattern</em> features (what was ordered and when), not from the measured values. Positive SHAP pushes the risk up.";
    drawRisk(i, thr); drawVitals(i);
  }

  function axes(ctx, W, H, padL, padB) {
    ctx.clearRect(0, 0, W, H);
    ctx.font = "15px system-ui, sans-serif"; ctx.fillStyle = Demo.cssVar("--ink-3"); ctx.strokeStyle = Demo.cssVar("--line"); ctx.lineWidth = 1;
  }
  function drawRisk(i, thr) {
    var cv = $("risk"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, padL = 52, padR = 14;
    var top = 12, rh = 250, lt = rh + 40, lh = H - lt - 26, maxH = stay.hour[stay.hour.length - 1];
    var X = function (h) { return padL + (W - padL - padR) * h / Math.max(maxH, 1); };
    var Y = function (r) { return top + rh * (1 - r); };
    axes(ctx, W, H);
    ctx.beginPath();
    [0, 0.25, 0.5, 0.75, 1].forEach(function (r) { ctx.moveTo(padL, Y(r)); ctx.lineTo(W - padR, Y(r)); ctx.fillText(r.toFixed(2), 6, Y(r) + 5); });
    ctx.stroke();
    // alarm shading (whole stay, faint) and onset lines
    ctx.fillStyle = "rgba(220,38,38,.08)";
    stay.risk.forEach(function (r, k) { if (r >= thr) ctx.fillRect(X(stay.hour[k]) - (W / maxH) / 2, top, W / Math.max(maxH, 1), rh); });
    if (stay.onset !== null) {
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.5; ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(X(stay.onset), top); ctx.lineTo(X(stay.onset), top + rh); ctx.stroke();
      ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X(stay.onset - 6), top); ctx.lineTo(X(stay.onset - 6), top + rh); ctx.stroke();
    }
    ctx.setLineDash([7, 5]); ctx.strokeStyle = Demo.cssVar("--ink-3"); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(padL, Y(thr)); ctx.lineTo(W - padR, Y(thr)); ctx.stroke(); ctx.setLineDash([]);
    // risk line: full stay faint, up to now strong
    function line(upto, color, width) {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
      for (var k = 0; k <= upto; k++) { var x = X(stay.hour[k]), y = Y(stay.risk[k]); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
    }
    line(stay.risk.length - 1, "rgba(42,120,214,.25)", 2); line(i, "#2a78d6", 3);
    ctx.fillStyle = "#2a78d6"; ctx.beginPath(); ctx.arc(X(stay.hour[i]), Y(stay.risk[i]), 6, 0, 7); ctx.fill();
    // labs bars
    var mx = Math.max.apply(null, stay.labs.map(function (v) { return v || 0; }).concat([1]));
    ctx.fillStyle = Demo.cssVar("--ink-3"); ctx.fillText("labs", 6, lt + 14);
    stay.labs.forEach(function (v, k) {
      if (!v) return; ctx.fillStyle = k <= i ? "#eb6834" : "rgba(235,104,52,.25)";
      var bh = lh * v / mx; ctx.fillRect(X(stay.hour[k]) - 3, lt + lh - bh, 6, bh);
    });
    ctx.fillStyle = Demo.cssVar("--ink-3");
    for (var t = 0; t <= maxH; t += maxH > 60 ? 12 : 6) ctx.fillText(t, X(t) - 6, H - 4);
    ctx.strokeStyle = Demo.cssVar("--ink"); ctx.globalAlpha = .35; ctx.beginPath(); ctx.moveTo(X(stay.hour[i]), top); ctx.lineTo(X(stay.hour[i]), lt + lh); ctx.stroke(); ctx.globalAlpha = 1;
  }
  function drawVitals(i) {
    var cv = $("vitals"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, padL = 70;
    var sigs = [["HR", "#e11d48"], ["MAP", "#2563eb"], ["Resp", "#16a34a"], ["Temp", "#d97706"]], rowH = H / sigs.length;
    var maxH = stay.hour[stay.hour.length - 1], X = function (h) { return padL + (W - padL - 10) * h / Math.max(maxH, 1); };
    axes(ctx, W, H);
    sigs.forEach(function (s, r) {
      var vals = stay[s[0]].filter(function (v) { return v !== null; });
      var y0 = r * rowH + 6, h = rowH - 14;
      ctx.fillStyle = Demo.cssVar("--ink-3"); ctx.fillText(s[0], 6, y0 + h / 2 + 5);
      ctx.strokeStyle = Demo.cssVar("--line"); ctx.beginPath(); ctx.moveTo(padL, y0 + h); ctx.lineTo(W - 10, y0 + h); ctx.stroke();
      if (!vals.length) return;
      var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals); if (hi - lo < 1e-6) { hi += 1; lo -= 1; }
      ctx.fillStyle = s[1];
      stay[s[0]].forEach(function (v, k) {
        if (v === null || k > i) return;
        ctx.beginPath(); ctx.arc(X(stay.hour[k]), y0 + h - h * (v - lo) / (hi - lo), 3.2, 0, 7); ctx.fill();
      });
      var last = null; for (var k = i; k >= 0; k--) if (stay[s[0]][k] !== null) { last = stay[s[0]][k]; break; }
      ctx.fillStyle = Demo.cssVar("--ink-2"); ctx.textAlign = "right"; ctx.fillText(last === null ? "–" : String(last), W - 12, y0 + 14); ctx.textAlign = "left";
    });
  }

  async function init() {
    data = await (await fetch("data/stays.json")).json();
    thrEl.value = data.threshold;
    document.querySelectorAll('input[name="site"]').forEach(function (r) { r.addEventListener("change", fillKinds); });
    $("kind").addEventListener("change", fillStays);
    $("stay").addEventListener("change", pick);
    hourEl.addEventListener("input", render);
    thrEl.addEventListener("input", render);
    $("thr-reset").addEventListener("click", function () { thrEl.value = data.threshold; render(); });
    $("onset-btn").addEventListener("click", function () { if (stay.onset !== null) { hourEl.value = stay.onset; render(); } });
    $("play").addEventListener("click", function () {
      if (timer) { clearInterval(timer); timer = null; $("play").textContent = "▶ Play"; return; }
      if (+hourEl.value >= +hourEl.max) hourEl.value = 0;
      $("play").textContent = "❚❚ Pause";
      timer = setInterval(function () {
        if (+hourEl.value >= +hourEl.max) { clearInterval(timer); timer = null; $("play").textContent = "▶ Play"; return; }
        hourEl.value = +hourEl.value + 1; render();
      }, 160);
    });
    document.addEventListener("themechange", render);
    fillKinds();
  }
  window.__demo = { data: function () { return data; } };
  init();
})();
