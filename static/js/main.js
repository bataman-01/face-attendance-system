/* Shared helpers: CSRF-aware fetch, toasts, confirm, sidebar toggle */
const CSRF = document.querySelector('meta[name="csrf-token"]')?.content || "";

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: { "X-CSRFToken": CSRF } };
  if (body !== null) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  let res, data = {};
  try { res = await fetch(url, opts); data = await res.json().catch(() => ({})); }
  catch (e) { return { ok: false, error: "Network error - is the server running?" }; }
  if (res.status === 401) { window.location = "/login"; }
  if (!res.ok && data.ok === undefined) data = { ok: false, error: "Request failed (" + res.status + ")" };
  return data;
}

function toast(message, type = "primary") {
  let box = document.querySelector(".toast-container");
  if (!box) { box = document.createElement("div"); box.className = "toast-container position-fixed top-0 end-0 p-3"; document.body.appendChild(box); }
  const el = document.createElement("div");
  el.className = `toast align-items-center text-bg-${type} border-0`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body"></div><button class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div>`;
  el.querySelector(".toast-body").textContent = message;
  box.appendChild(el);
  const t = new bootstrap.Toast(el, { delay: 4200 }); t.show();
  el.addEventListener("hidden.bs.toast", () => el.remove());
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("menuBtn")?.addEventListener("click", () => document.getElementById("sidebar").classList.toggle("open"));
  document.querySelectorAll(".alert-auto").forEach(a => setTimeout(() => bootstrap.Alert.getOrCreateInstance(a).close(), 6000));
});

/* Privacy: switch the webcam off when the admin leaves a camera page. */
function stopCameraOnLeave() {
  window.addEventListener("pagehide", () => {
    const fd = new FormData(); fd.append("csrf_token", CSRF);
    navigator.sendBeacon("/api/camera/stop", fd);
  });
}
