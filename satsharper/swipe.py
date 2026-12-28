"""One slider for the map: left picture, right picture, and a line to drag.

ipyleaflet has its own slider, but it can leave old lines on the map when the pictures change quickly (seen in
VS Code). This one is a single small widget. It lives as long as the map and only changes what it shows."""

try:
    import anywidget
except ImportError:  # installed without its requirements
    raise ImportError("SatSharper needs one more small package. Run: %pip install anywidget  and restart.") from None
import traitlets

_ESM = """
function render({ model, el }) {
  el.style.display = "none";
  let map = null, line = null, last = "", alive = true, drag = false;
  let focus = null, resize = null, mutations = null, frameId = 0;
  const events = new AbortController();
  const schedule = () => { if (alive && !frameId) frameId = requestAnimationFrame(frame); };
  const names = ["ss_low", "ss_high", "ev_low", "ev_high"];
  const pane = (n) => map.querySelector(".leaflet-" + n + "-pane");

  function build() {
    const root = el.closest(".satsharper-map");
    map = root && root.querySelector(".leaflet-container");
    if (!map) return false;
    map.querySelectorAll(".ss-swipe").forEach((x) => x.remove());      // never more than one
    line = document.createElement("div");
    line.className = "ss-swipe";
    line.innerHTML = '<span class="ss-left"></span><button type="button" aria-label="Drag to compare"></button><span class="ss-right"></span>';
    map.appendChild(line);
    const knob = line.querySelector("button");
    knob.setAttribute("role", "slider");
    knob.setAttribute("aria-valuemin", "2");
    knob.setAttribute("aria-valuemax", "98");
    knob.setAttribute("aria-valuenow", Math.round(model.get("position") * 100));
    // Run locally so controls remain accessible while the kernel is reading remote images.
    map.querySelectorAll(".ss-focus").forEach((x) => x.remove());
    focus = document.createElement("button");
    focus.type = "button";
    focus.className = "ss-focus";
    function compact(on) {
      map.classList.toggle("ss-focused", on);
      focus.title = on ? "Show panels (H)" : "Hide panels (H)";
      focus.setAttribute("aria-label", focus.title);
      focus.setAttribute("aria-pressed", String(on));
      const path = on ? "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6" :
                        "M9 3v6H3 M21 9h-6V3 M15 21v-6h6 M3 15h6v6";
      focus.innerHTML = '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="' + path + '"/></svg>';
      last = ""; schedule();
    }
    compact(false);
    map.appendChild(focus);
    const toggle = () => compact(!map.classList.contains("ss-focused"));
    focus.addEventListener("click", (e) => { e.stopPropagation(); toggle(); });
    map.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.altKey || e.metaKey || e.target.closest("input,textarea,select,[contenteditable=true]")) return;
      if (e.key.toLowerCase() === "h" || (e.key === "Escape" && map.classList.contains("ss-focused"))) {
        e.preventDefault(); e.stopPropagation();
        if (!e.repeat) { toggle(); focus.focus({preventScroll:true}); }
      }
    }, {signal:events.signal, capture:true});
    resize = new ResizeObserver(schedule);
    resize.observe(map);
    for (const box of map.querySelectorAll(".leaflet-bottom,.leaflet-top")) resize.observe(box);
    mutations = new MutationObserver(schedule);
    const movable = map.querySelector(".leaflet-map-pane");
    if (movable) mutations.observe(movable, {attributes:true, attributeFilter:["style","class"],childList:true});
    const stop = (e) => e.stopPropagation();
    for (const t of ["mousedown", "touchstart", "dblclick", "click", "wheel"]) line.addEventListener(t, stop);
    for (const t of ["mousedown", "touchstart", "dblclick", "wheel"]) focus.addEventListener(t, stop);
    line.addEventListener("pointerdown", (e) => {
      knob.focus({preventScroll:true});
      e.stopPropagation(); e.preventDefault(); drag = true; line.setPointerCapture(e.pointerId);
    });
    line.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const b = map.getBoundingClientRect();
      place(Math.min(0.98, Math.max(0.02, (e.clientX - b.left) / b.width)));
    });
    const end = () => { if (drag) { drag = false; model.save_changes(); } };
    line.addEventListener("pointerup", end);
    line.addEventListener("pointercancel", end);
    line.addEventListener("lostpointercapture", end);
    knob.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: -0.02, ArrowRight: 0.02, Home: -1, End: 1 }[e.key];
      if (step) { e.preventDefault(); e.stopPropagation(); place(Math.min(0.98, Math.max(0.02, model.get("position") + step))); model.save_changes(); }
    });
    text();
    return true;
  }
  function place(p) { model.set("position", p); last = ""; schedule(); }
  function text() {
    if (!line) return;
    line.querySelector(".ss-left").textContent = model.get("left");
    line.querySelector(".ss-right").textContent = model.get("right");
  }
  // The labels stay at the bottom. When the line comes near the box in the corner, they move up above it.
  function labels(b, x) {
    const left = line.querySelector(".ss-left"), right = line.querySelector(".ss-right");
    // When the line is behind a pane, move its grip into the free strip below it.
    let y = b.height / 2, up = 26;
    for (const node of map.querySelectorAll(".leaflet-top .leaflet-control")) {
      const r = node.getBoundingClientRect();
      if (r.width && b.left + x + 21 > r.left && b.left + x - 21 < r.right &&
          b.top + y + 21 > r.top && b.top + y - 21 < r.bottom) {
        y = Math.min(b.height - 54, r.bottom - b.top + 30);
      }
    }
    line.querySelector("button").style.top = y + "px";
    for (const box of map.querySelectorAll(".ss-compare")) {
      const r = box.getBoundingClientRect();
      if (r.width && b.left + x - 30 - left.offsetWidth < r.right) up = Math.max(up, b.bottom - r.top + 10);
    }
    left.style.bottom = right.style.bottom = up + "px";
  }
  // Request one frame per movement or resize. Idle maps do no layout polling.
  function frame() {
    frameId = 0;
    if (!alive) return;
    if (el.isConnected || map) {
      if (!map || !map.isConnected) { map = null; build(); }
      if (map) {
        const on = model.get("panes");
        if (!on.length && last === "off") return;
        const p = model.get("position"), b = map.getBoundingClientRect();
        const first = on.length ? pane(on[0]) : null, o = first ? first.getBoundingClientRect() : b;
        const x = Math.round((b.left - o.left + b.width * p) * 10) / 10;
        const box = [...map.querySelectorAll(".ss-compare")].find((x) => x.offsetHeight);
        const panelHeight = map.querySelector(".ss-tools")?.offsetHeight;
        const key = [on.join(), !!first, x, p, b.width, b.height, panelHeight, box ? box.offsetHeight : 0, model.get("left"), model.get("right")].join("|");
        if (key !== last) {
          last = on.length ? key : "off";
          line.style.display = on.length ? "" : "none";
          line.style.left = p * 100 + "%";
          line.querySelector("button").setAttribute("aria-valuenow", Math.round(p * 100));
          labels(b, b.width * p);
          for (const n of names) {
            const q = pane(n);
            if (!q) continue;
            const k = on.indexOf(n), far = 1e6;
            q.style.clipPath = k < 0 ? "" : k === 0
              ? `polygon(${-far}px ${-far}px, ${x}px ${-far}px, ${x}px ${far}px, ${-far}px ${far}px)`
              : `polygon(${x}px ${-far}px, ${far}px ${-far}px, ${far}px ${far}px, ${x}px ${far}px)`;
          }
        }
      }
    }
    if (!map) schedule();
  }
  const update = () => { text(); schedule(); };
  const signals = "change:panes change:position change:left change:right";
  model.on(signals, update);
  schedule();
  return () => {
    alive = false; events.abort(); cancelAnimationFrame(frameId);
    model.off(signals, update);
    resize?.disconnect(); mutations?.disconnect();
    map?.classList.remove("ss-focused"); line?.remove(); focus?.remove();
  };
}
export default { render };
"""

_CSS = """
.satsharper-map button.ss-focus {position:absolute;right:10px;top:12px;width:42px;height:42px;z-index:1005;
  display:grid;place-items:center;cursor:pointer;background:#fff;color:#23363d;border-radius:5px;
  border:1px solid #15293218;box-shadow:0 1px 5px #15293236;padding:0}
.satsharper-map .ss-focus:hover,.satsharper-map .ss-focus[aria-pressed=true] {background:#dbf1ee}
.satsharper-map .ss-focused .leaflet-control:not(.leaflet-control-attribution) {display:none!important}
.satsharper-map .ss-swipe button:focus-visible,.satsharper-map button.ss-focus:focus-visible {outline:3px solid #16827a}
@container (max-width:550px) {
  .satsharper-map .ss-swipe span {font-size:10px!important;padding:3px 5px!important}
}
.satsharper-map .ss-swipe {position:absolute;top:0;bottom:0;width:34px;margin-left:-17px;z-index:650;cursor:ew-resize;touch-action:none;}
.satsharper-map .ss-swipe::before {content:"";position:absolute;top:0;bottom:0;left:15.5px;width:3px;background:#FFCB57;box-shadow:0 0 4px #0006;}
.satsharper-map .ss-swipe button {position:absolute;top:50%;left:-3px;width:40px;height:40px;margin-top:-20px;border-radius:50%;
  border:2px solid #FFCB57;background:#fff;cursor:ew-resize;padding:0;box-shadow:0 1px 6px #0007;}
.satsharper-map .ss-swipe button::before {content:"\\2194";font:700 20px/34px system-ui,sans-serif;color:#102f41;}
.satsharper-map .ss-swipe span {position:absolute;bottom:26px;white-space:nowrap;padding:6px 11px;border-radius:6px;pointer-events:none;
  background:rgba(13,32,43,.92);color:#fff;font:600 13px/18px system-ui,sans-serif;box-shadow:0 1px 6px #04182640;}
.satsharper-map .ss-swipe .ss-left {right:26px;}
.satsharper-map .ss-swipe .ss-right {left:26px;}
"""


class Swipe(anywidget.AnyWidget):
    """panes: () hides the line. ("ss_low", "ss_high") shows the first pane left of the line and the second right of it."""

    _esm = _ESM
    _css = _CSS
    panes = traitlets.Tuple(()).tag(sync=True)
    position = traitlets.Float(0.5).tag(sync=True)
    left = traitlets.Unicode("Before").tag(sync=True)
    right = traitlets.Unicode("After").tag(sync=True)

    def show(self, low, high, left, right):
        with self.hold_sync():
            self.panes, self.left, self.right = (low, high), left, right

    def hide(self):
        self.panes = ()
