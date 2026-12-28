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
    const stop = (e) => e.stopPropagation();
    for (const t of ["mousedown", "touchstart", "dblclick", "click", "wheel"]) line.addEventListener(t, stop);
    line.addEventListener("pointerdown", (e) => {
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
    knob.addEventListener("keydown", (e) => {
      const step = { ArrowLeft: -0.02, ArrowRight: 0.02 }[e.key];
      if (step) { e.preventDefault(); e.stopPropagation(); place(Math.min(0.98, Math.max(0.02, model.get("position") + step))); model.save_changes(); }
    });
    text();
    return true;
  }
  function place(p) { model.set("position", p); last = ""; }
  function text() {
    if (!line) return;
    line.querySelector(".ss-left").textContent = model.get("left");
    line.querySelector(".ss-right").textContent = model.get("right");
  }
  // The labels stay at the bottom. When the line comes near the box in the corner, they move up above it.
  function labels(b, x) {
    const left = line.querySelector(".ss-left"), right = line.querySelector(".ss-right");
    let up = 26;
    for (const box of map.querySelectorAll(".ss-compare")) {
      const r = box.getBoundingClientRect();
      if (r.width && b.left + x - 30 - left.offsetWidth < r.right) up = Math.max(up, b.bottom - r.top + 10);
    }
    left.style.bottom = right.style.bottom = up + "px";
  }
  // Leaflet moves its panes while the map moves, so the cut is renewed before every frame. It costs nothing when nothing moved.
  function frame() {
    if (!alive) return;
    if (el.isConnected || map) {
      if (!map || !map.isConnected) { map = null; build(); }
      if (map) {
        const on = model.get("panes");
        if (!on.length && last === "off") { requestAnimationFrame(frame); return; }
        const p = model.get("position"), b = map.getBoundingClientRect();
        const first = on.length ? pane(on[0]) : null, o = first ? first.getBoundingClientRect() : b;
        const x = Math.round((b.left - o.left + b.width * p) * 10) / 10;
        const box = map.querySelector(".ss-compare:not([style*='none'])");
        const key = [on.join(), x, p, b.width, box ? box.offsetHeight : 0, model.get("left")].join("|");
        if (key !== last) {
          last = on.length ? key : "off";
          line.style.display = on.length ? "" : "none";
          line.style.left = p * 100 + "%";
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
    requestAnimationFrame(frame);
  }
  model.on("change:left change:right", text);
  requestAnimationFrame(frame);
  return () => { alive = false; if (line) line.remove(); };
}
export default { render };
"""

_CSS = """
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
