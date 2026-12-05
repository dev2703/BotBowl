"use strict";
const $ = (id) => document.getElementById(id);
const client = (sessionStorage.botbowlOperator ||= crypto.randomUUID());
const views = ["wrist", "side"];
const jointKeys = [
  "j1_deg",
  "j2_deg",
  "j3_deg",
  "j4_deg",
  "j5_deg",
  "j6_deg",
  "gripper_deg",
];
let state = null,
  list = [],
  review = null,
  marks = [],
  dirty = false,
  busy = false;
let view = "capture",
  activeNumber = null,
  localError = "",
  reviewRequest = 0;
const pad = (n) => String(n).padStart(3, "0");
const clock = (sec) =>
  [Math.floor(sec / 60), Math.floor(sec % 60)]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
const el = (tag, text, cls) =>
  Object.assign(document.createElement(tag), {
    textContent: text ?? "",
    className: cls || "",
  });
async function api(path, data) {
  const options =
    data === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        };
  const res = await fetch("/api/" + path, options);
  if (!res.ok) {
    const msg = await res.json().catch(() => ({}));
    throw Error(msg.error || "Request failed (" + res.status + ")");
  }
  return res.json();
}
function alertText() {
  const text = localError || state?.error || "";
  $("alert").textContent = text;
  $("alert").hidden = !text;
}
function error(exc) {
  localError = exc.message;
  alertText();
}
function feeds(container) {
  const root = $(container);
  root.replaceChildren();
  for (const view of views) {
    const fig = el("figure", "", "feed");
    const img = el("img");
    img.alt = view + " camera view";
    img.hidden = true;
    const off = el("span", "Waiting for camera", "novideo");
    fig.append(
      img,
      off,
      el("figcaption", view === "wrist" ? "Wrist camera" : "Side camera"),
    );
    root.append(fig);
  }
}
function angles(target, values) {
  const root = $(target);
  if (!root.children.length) {
    jointKeys.forEach((_, i) => {
      const cell = el("div", "", "encoder");
      cell.append(
        el("small", i === 6 ? "Gripper" : "J" + (i + 1)),
        el("strong", "—"),
      );
      root.append(cell);
    });
  }
  Array.from(root.children).forEach((cell, i) => {
    cell.lastChild.textContent = values
      ? Number(values[i]).toFixed(1) + "°"
      : "—";
  });
}
function paint() {
  const s = state;
  if (!s) return;
  const active = s.active,
    connected = !!s.angles;
  $("hardware").lastChild.textContent = connected
    ? "B601-RS connected"
    : "Arm offline";
  $("hardware").classList.toggle("on", connected);
  $("sessionState").textContent = active
    ? "Recording"
    : s.gravity
      ? "Hand teaching"
      : "Standby";
  $("sessionState").classList.toggle("live", !!active);
  $("recLamp").classList.toggle("live", !!active);
  $("cameraCount").textContent =
    Object.values(s.cameras).filter(Boolean).length + " / 2 online";
  $("epNum").textContent = pad(active?.number || s.next);
  $("elapsed").textContent = clock(active?.duration || 0);
  $("frameCount").textContent = (active?.frames || 0) + " recorded frames";
  $("gravity").setAttribute("aria-checked", String(s.gravity));
  $("gravity").disabled = busy || (!connected && !s.gravity);
  $("gravityStatus").textContent = s.gravity ? "On · hand guiding" : "Off";
  $("dataset").disabled = !!active;
  if (active) $("dataset").value = active.dataset;
  $("record").disabled =
    busy ||
    (!active &&
      (!connected ||
        !s.gravity ||
        !Object.values(s.cameras).every(Boolean) ||
        !$("dataset").value.trim()));
  $("record").classList.toggle("recording", !!active);
  $("recText").textContent = active ? "Finish episode" : "Record episode";
  angles("liveAngles", s.angles);
  alertText();
}
async function refresh() {
  try {
    const s = await api("status");
    const prev = activeNumber;
    state = s;
    activeNumber = s.active?.number ?? null;
    paint();
    if (prev !== activeNumber) await loadList();
  } catch (exc) {
    state = null;
    $("record").disabled = $("gravity").disabled = true;
    $("hardware").lastChild.textContent = "Studio offline";
    error(exc);
  }
  setTimeout(refresh, 350);
}
async function command(action) {
  if (busy) return;
  busy = true;
  paint();
  try {
    localError = "";
    state = await api("control/" + action, {
      client,
      dataset: $("dataset").value,
    });
    await loadList();
  } catch (exc) {
    error(exc);
  } finally {
    busy = false;
    paint();
  }
}
$("gravity").onclick = () => command(state?.gravity ? "disable" : "enable");
$("record").onclick = () => command(state?.active ? "finish" : "record");
$("dataset").value = localStorage.botbowlDataset || "Bowling pins";
$("dataset").oninput = () => {
  localStorage.botbowlDataset = $("dataset").value;
  paint();
};
setInterval(() => {
  if (state?.gravity) api("control/heartbeat", { client }).catch(error);
}, 2000);
async function preview(cam, index) {
  const fig = $("liveFeeds").children[index],
    img = fig.querySelector("img"),
    off = fig.querySelector(".novideo");
  if (view === "capture" && !document.hidden) {
    if (state?.cameras[cam]) {
      try {
        const res = await fetch("/api/camera/" + cam, { cache: "no-store" });
        if (!res.ok) throw Error();
        const url = URL.createObjectURL(await res.blob());
        const old = img.src;
        img.src = url;
        img.hidden = false;
        off.hidden = true;
        if (old.startsWith("blob:")) URL.revokeObjectURL(old);
      } catch {
        img.hidden = true;
        off.hidden = false;
      }
    } else {
      img.hidden = true;
      off.hidden = false;
    }
  }
  setTimeout(() => preview(cam, index), 170);
}
function leaveReview() {
  return !dirty || window.confirm("Discard unsaved label changes?");
}
async function switchTab(target) {
  if (view === "library" && target !== "library" && !leaveReview())
    return false;
  if (target !== "library" && dirty) {
    dirty = false;
    review = null;
  }
  view = target;
  $("capture").hidden = target !== "capture";
  $("library").hidden = target !== "library";
  $("captureTab").classList.toggle("selected", target === "capture");
  $("libraryTab").classList.toggle("selected", target === "library");
  if (target === "library") await loadList();
  return true;
}
async function library() {
  await switchTab("library");
  const candidate = list.find((e) => e.status !== "Recording");
  if (candidate && !review) await select(candidate.number);
}
$("captureTab").onclick = () => switchTab("capture").catch(error);
$("libraryTab").onclick = $("viewAll").onclick = () => library().catch(error);
function itemRow(item) {
  const button = el("button", "", "row");
  button.classList.toggle(
    "active",
    view === "library" && item.number === review?.episode.number,
  );
  button.disabled = item.status === "Recording";
  button.append(
    el("b", "EP " + pad(item.number)),
    el("span", item.dataset, "ds"),
    el("span", item.status === "Saved" ? item.outcome : item.status, "out"),
  );
  button.onclick = async () => {
    try {
      await switchTab("library");
      await select(item.number);
    } catch (exc) {
      error(exc);
    }
  };
  return button;
}
function drawList() {
  $("libraryCount").textContent =
    list.length + " episode" + (list.length === 1 ? "" : "s");
  for (const [root, items] of [
    [$("recents"), list.slice(0, 3)],
    [$("episodeList"), list],
  ]) {
    root.replaceChildren(...items.map(itemRow));
    if (!items.length)
      root.append(
        el("div", "Your first recorded episode will appear here.", "empty"),
      );
  }
}
async function loadList() {
  list = await api("episodes");
  drawList();
}
function cursor() {
  const idx = +$("scrubber").value,
    row = review.rows[idx],
    n = review.episode.number;
  $("prev").disabled = !row || idx === 0;
  $("next").disabled = !row || idx === review.rows.length - 1;
  $("mark").disabled = !row;
  $("cursor").textContent = row
    ? "F" + idx + " · " + Number(row.t_s).toFixed(2) + " s"
    : "No frames";
  angles("frameAngles", row ? jointKeys.map((j) => row[j]) : null);
  views.forEach((v, i) => {
    const fig = $("reviewFeeds").children[i],
      img = fig.querySelector("img");
    img.hidden = !row;
    fig.querySelector(".novideo").hidden = !!row;
    if (row) img.src = "/api/episodes/" + n + "/" + v + "/" + idx + ".jpg";
  });
}
function drawMarks() {
  $("markers").replaceChildren();
  for (const m of marks) {
    const b = el("button", "F" + m.frame + " · " + m.stage + " ×", "marker");
    b.title = "Remove phase marker";
    b.onclick = () => {
      marks = marks.filter((x) => x !== m);
      changed();
      drawMarks();
    };
    $("markers").append(b);
  }
}
function changed() {
  dirty = true;
  $("saved").textContent = "Unsaved changes";
  $("export").hidden = true;
}
async function select(n) {
  if (!leaveReview()) return;
  const request = ++reviewRequest;
  const result = await api("episodes/" + n);
  if (request !== reviewRequest) return;
  review = result;
  dirty = false;
  drawList();
  const e = review.episode;
  $("review").replaceChildren($("reviewTemplate").content.cloneNode(true));
  $("reviewTitle").textContent = "Episode " + pad(e.number);
  $("export").href = "/api/episodes/" + n + "/export.mcap";
  $("reviewDataset").value = e.dataset;
  $("outcome").value = e.outcome;
  $("failure").value = e.failure_mode;
  $("notes").value = e.notes;
  ["reviewDataset", "outcome", "failure", "notes"].forEach(
    (id) => ($(id).oninput = changed),
  );
  $("scrubber").max = Math.max(0, review.rows.length - 1);
  $("scrubber").oninput = cursor;
  $("prev").onclick = () => {
    $("scrubber").stepDown();
    cursor();
  };
  $("next").onclick = () => {
    $("scrubber").stepUp();
    cursor();
  };
  feeds("reviewFeeds");
  cursor();
  marks = e.markers.map((m) => ({ ...m }));
  drawMarks();
  $("mark").onclick = () => {
    const frame = +$("scrubber").value;
    marks = marks.filter((m) => m.frame !== frame);
    marks.push({ frame, stage: $("phase").value });
    marks.sort((a, b) => a.frame - b.frame);
    changed();
    drawMarks();
  };
  $("saveLabels").onclick = async () => {
    const btn = $("saveLabels");
    btn.disabled = true;
    try {
      const update = await api("episodes/" + n + "/labels", {
        dataset: $("reviewDataset").value,
        outcome: $("outcome").value,
        failure_mode: $("failure").value,
        notes: $("notes").value,
        markers: marks,
      });
      if (review?.episode.number === n) {
        review.episode = update;
        dirty = false;
        $("saved").textContent = "Labels saved";
        $("export").hidden = false;
      }
      await loadList();
      localError = "";
      alertText();
    } catch (exc) {
      error(exc);
    } finally {
      btn.disabled = false;
    }
  };
}
window.addEventListener("beforeunload", (e) => {
  if (dirty || state?.active) {
    e.preventDefault();
    e.returnValue = "";
  }
});
feeds("liveFeeds");
views.forEach(preview);
refresh();
loadList().catch(error);
