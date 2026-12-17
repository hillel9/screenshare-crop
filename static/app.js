const $ = (id) => document.getElementById(id);
const drop = $("drop"), picker = $("file");
let busy = false;

function setBusy(on) {
  busy = on;
  drop.disabled = on;
  document.querySelectorAll("#samples button").forEach((button) => { button.disabled = on; });
}

function mode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function start(request, name) {
  if (busy) return;
  setBusy(true);
  $("result").hidden = true;
  $("status").hidden = false;
  $("status-name").textContent = name;
  $("status-step").textContent = "Sending the file";
  try {
    const response = await request();
    const started = await response.json();
    if (!response.ok) throw new Error(started.error || "The file could not be sent.");
    await follow(started.job, name);
  } catch (error) {
    showFailure(error.message);
  }
  $("status").hidden = true;
  setBusy(false);
}

async function follow(id, name) {
  for (;;) {
    const job = await (await fetch(`/api/job/${id}`)).json();
    if (job.status === "done") return show(id, name, job.result);
    if (job.status === "error") throw new Error(job.error);
    $("status-step").textContent = job.step;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
}

function showFailure(text) {
  $("verdict").className = "verdict failed";
  $("message").textContent = text;
  $("reason").textContent = "";
  $("notes").replaceChildren();
  $("outputs").replaceChildren();
  document.querySelector(".columns").hidden = true;
  $("result").hidden = false;
}

function show(id, name, result) {
  const base = `/outputs/${id}/`;
  $("verdict").className = result.found ? "verdict" : "verdict none";
  $("message").textContent = result.message;
  $("reason").textContent = result.reason || "";
  $("notes").replaceChildren(...result.notes.map((note) => el("li", { textContent: note })));

  const columns = document.querySelector(".columns");
  columns.hidden = false;
  columns.classList.toggle("single", !result.found);
  $("source-name").textContent = name;
  $("source-name").previousSibling.textContent = result.found ? "What was found in " : "What was checked: ";
  $("preview").src = base + result.preview;

  const source = result.source, box = $("box");
  let sizes = `Original: ${source.width} × ${source.height}`;
  if (source.type === "video") sizes += `, ${source.seconds} seconds`;
  box.hidden = !result.found;
  if (result.found) {
    box.style.left = `${(result.box.x / source.width) * 100}%`;
    box.style.top = `${(result.box.y / source.height) * 100}%`;
    box.style.width = `${(result.box.width / source.width) * 100}%`;
    box.style.height = `${(result.box.height / source.height) * 100}%`;
    sizes += `. Cropped: ${result.box.width} × ${result.box.height}`;
    if (result.decided === "auto") {
      sizes += result.kind === "slide" ? ". Treated as slides, because the area stays still between changes"
                                       : ". Treated as a shared screen, because the area keeps changing";
    }
  }
  $("sizes").textContent = sizes + ".";

  const stem = name.replace(/\.[^.]+$/, "");
  $("outputs").replaceChildren(...result.outputs.map((output) => {
    const url = base + output.file;
    const media = output.type === "video"
      ? el("video", { src: url, controls: true, preload: "metadata" })
      : el("img", { src: url, alt: output.label });
    const link = el("a", { className: "plain", href: url, download: `${stem}-${output.file}`, textContent: "Download" });
    return el("div", { className: "output" }, media, el("div", { className: "bar" }, el("span", { textContent: output.label }), link));
  }));
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function send(file) {
  if (!file) return;
  if (!/^(image|video)\//.test(file.type)) return showFailure("Drop a picture or a video clip. This file is neither.");
  const query = new URLSearchParams({ mode: mode(), name: file.name });
  start(() => fetch(`/api/crop?${query}`, { method: "POST", body: file }), file.name);
}

drop.addEventListener("click", () => picker.click());
picker.addEventListener("change", () => { send(picker.files[0]); picker.value = ""; });
["dragenter", "dragover"].forEach((type) => drop.addEventListener(type, (event) => {
  event.preventDefault();
  drop.classList.add("over");
}));
["dragleave", "drop"].forEach((type) => drop.addEventListener(type, () => drop.classList.remove("over")));
// A file dropped anywhere on the page is taken, so a near miss does not open the file in the browser.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => {
  event.preventDefault();
  send(event.dataTransfer.files[0]);
});

fetch("/api/samples").then((response) => response.json()).then((names) => {
  $("samples").replaceChildren(...names.map((name) => {
    const button = el("button", { type: "button", className: "plain", textContent: name });
    const query = new URLSearchParams({ mode: "auto", sample: name });
    button.addEventListener("click", () => {
      query.set("mode", mode());
      start(() => fetch(`/api/crop?${query}`, { method: "POST" }), name);
    });
    return button;
  }));
});
