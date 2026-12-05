"use strict";

// All panel poses are rigid transforms in the session reference space. Sizes are in metres.
function makeOperatorPanels() {
  const definitions = [
    ["status", "OPERATOR", 0, -0.23, -0.64, 0.42, 0.19],
    ["queue", "FAILURE QUEUE", -0.37, 0, -0.64, 0.29, 0.19],
    ["target", "BUTTON TARGET", 0.37, 0, -0.64, 0.29, 0.19],
    ["camera", "RECORDED SIDE CAMERA", -0.37, -0.24, -0.64, 0.29, 0.18],
  ];
  return definitions.map(([id, title, x, y, z, width, height]) => {
    const surface = document.createElement("canvas");
    surface.width = 640;
    surface.height = Math.round(640 * height / width);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return {id, title, x, y, z, width, height, surface, texture, model: null};
  });
}

function visiblePanels(panels) {
  return panels.filter(p => p.id === "status" || (p.id === "queue" && lastStatus?.recovery?.episodes?.length)
    || (p.id === "target" && lastStatus?.button) || (p.id === "camera" && lastStatus?.button?.camera));
}

function placePanels(panels, viewer) {
  for (const p of panels) {
    const yaw = Math.atan2(-p.x, -p.z);
    const offset = poseInto(new Float32Array(16), p.x, p.y, p.z, 0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2));
    p.model = mul(viewer, offset);
  }
}

function panelHit(panels, ray) {
  let closest = null;
  for (const panel of panels) {
    const m = mul(rigidInverse(panel.model), ray);
    if (m[10] <= 0.001) continue;
    const distance = m[14] / m[10];
    if (distance < 0 || distance > 3 || (closest && distance >= closest.distance)) continue;
    const u = 0.5 + (m[12] - distance * m[8]) / panel.width;
    const v = 0.5 - (m[13] - distance * m[9]) / panel.height;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) closest = {panel, distance, u, v};
  }
  return closest;
}

function queueRows(recovery) {
  const active = recovery.episodes.findIndex(e => e.id === recovery.episode);
  const start = Math.max(0, Math.min(active - 2, recovery.episodes.length - 5));
  return recovery.episodes.slice(start, start + 5);
}

function panelAction(hit) {
  const r = lastStatus?.recovery;
  if (!r || !hit) return;
  const y = hit.v * hit.panel.surface.height;
  if (hit.panel.id === "queue" && !lastStatus.running && r.mode !== "correction") {
    const entry = queueRows(r)[Math.floor((y - 78) / 56)];
    if (entry) issue("open", {episode: entry.id});
  }
  if (hit.panel.id === "target" && r.mode === "review" && y > hit.panel.surface.height - 82) {
    if (hit.u < 0.62) reviewAction("takeover");
    else {
      const next = r.episodes[(r.episodes.findIndex(e => e.id === r.episode) + 1) % r.episodes.length];
      if (next) issue("open", {episode: next.id});
    }
  }
  if (hit.panel.id === "target" && r.mode === "saved" && y > hit.panel.surface.height - 82) {
    savedAction(hit.u < 0.65 ? "upload" : "next");
  }
}

// Retain the initial grip-to-panel transform so grabbing a corner never snaps the panel.
function updatePanelHand(hand, panels, grip, ray, squeeze, trigger) {
  const hit = ray && panelHit(panels, ray);
  if (!grip || !squeeze || !panels.includes(hand.held)) hand.held = null;
  if (grip && hit && squeeze && !hand.squeeze) {
    hand.held = hit.panel;
    hand.offset = mul(rigidInverse(grip), hit.panel.model);
  }
  if (hand.held) hand.held.model = mul(grip, hand.offset);
  if (hit && !squeeze && trigger && !hand.trigger) panelAction(hit);
  hand.squeeze = squeeze;
  hand.trigger = trigger;
  return hit;
}

let cameraUrl = "", cameraImage = null;
function requestCameraFrame(r) {
  const url = "/frames/" + encodeURIComponent(r.episode) + "/" + r.frame;
  if (url === cameraUrl) return;
  cameraUrl = url;
  cameraImage = null;
  const img = new Image();
  img.onload = () => { if (url === cameraUrl) { cameraImage = img; statusDirty = true; } };
  img.src = url;
}

function paintPanel(p, hit, held) {
  const c = p.surface.getContext("2d"), w = p.surface.width, h = p.surface.height;
  const s = lastStatus, r = s?.recovery, gold = "#ffcd33";
  c.fillStyle = "#16191b"; c.fillRect(0, 0, w, h);
  c.fillStyle = gold;
  for (let x = -16; x < w; x += 36) {
    c.beginPath(); c.moveTo(x, 9); c.lineTo(x + 9, 0); c.lineTo(x + 26, 0); c.lineTo(x + 17, 9); c.fill();
  }
  function label(text, x, y, size, color = "#f2f3ed") {
    c.fillStyle = color; c.font = "bold " + size + "px monospace"; c.fillText(text, x, y, w - x - 16);
  }
  label(p.title, 18, 49, 29, gold);
  label(held === p ? "MOVING" : "L GRIP · MOVE", 410, 45, 20, "#a6b1ad");
  if (p.id === "status") {
    drawHud(); c.drawImage(hud, 0, 55, w, h - 55);
  } else if (p.id === "queue") {
    queueRows(r).forEach((e, i) => {
      const top = 78 + i * 56, selected = e.id === r.episode;
      if (selected) { c.fillStyle = "#443b17"; c.fillRect(0, top, w, 53); }
      label(e.id + "   " + e.reason, 18, top + 36, 25, selected ? gold : "#d7ddd8");
    });
    label("L TRIGGER · SELECT", 18, h - 12, 20, "#a6b1ad");
  } else if (p.id === "target") {
    const b = s.button, ratio = Math.max(0, Math.min(1, b.depth_mm / b.travel_mm));
    label(b.target.toUpperCase() + " BUTTON", 18, 120, 45);
    label("PRESS DEPTH", 18, 177, 24, "#a6b1ad");
    label(b.depth_mm.toFixed(1) + " / " + b.travel_mm.toFixed(1) + " mm", 18, 229, 36);
    c.fillStyle = "#3c403d"; c.fillRect(18, 251, w - 36, 22);
    c.fillStyle = gold; c.fillRect(18, 251, (w - 36) * ratio, 22);
    label(b.actuated ? "ACTUATED" : "AWAITING PRESS", 18, 318, 26, b.actuated ? "#79dbaa" : "#e6bd71");
    if (r?.mode === "review") {
      c.fillStyle = "#443b17"; c.fillRect(0, h - 82, w, 82);
      label("TAKE OVER", 22, h - 29, 28, gold); label("SKIP  ›", 426, h - 29, 28);
    } else if (r?.mode === "saved") {
      const split = Math.round(w * 0.65);
      c.fillStyle = canUpload(b.upload_state) ? "#235644" : "#303633"; c.fillRect(0, h - 82, split - 2, 82);
      c.fillStyle = b.upload_state === "uploading" ? "#303633" : "#38454c"; c.fillRect(split, h - 82, w - split, 82);
      label("Upload to Antioch", 18, h - 30, 30, canUpload(b.upload_state) ? "#e0ffeb" : "#a6b1ad");
      label("Next", split + 24, h - 30, 30, b.upload_state === "uploading" ? "#a6b1ad" : "#f2f3ed");
    } else label("FIXES SAVED   " + (s.ok ?? 0), 18, h - 30, 25, "#a6b1ad");
  } else if (r) {
    requestCameraFrame(r);
    if (cameraImage) {
      const scale = Math.min(w / cameraImage.width, (h - 103) / cameraImage.height);
      const width = cameraImage.width * scale, height = cameraImage.height * scale;
      c.drawImage(cameraImage, (w - width) / 2, 59, width, height);
    }
    label("EP " + r.episode + "   FRAME " + r.frame, 18, h - 12, 23);
  }
  if (hit?.panel === p || held === p) {
    c.strokeStyle = gold; c.lineWidth = 6; c.strokeRect(3, 3, w - 6, h - 6);
    if (hit?.panel === p) { c.beginPath(); c.arc(hit.u*w, hit.v*h, 8, 0, 2*Math.PI); c.stroke(); }
  }
  gl.bindTexture(gl.TEXTURE_2D, p.texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, p.surface);
}
