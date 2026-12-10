/* 30fps Canvas 2D Neural Brain: rotating wireframe icosahedron + inner particle sphere.
 * Reacts to state: idle | listening | thinking | speaking.
 * Pauses automatically when document.hidden or window is minimized/hidden.
 */
(function () {
  const TARGET_FPS = 30;
  const FRAME_MS = 1000 / TARGET_FPS;

  // Build regular icosahedron vertices & edges
  const phi = (1 + Math.sqrt(5)) / 2;
  const rawVerts = [
    [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
    [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
    [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
  ];
  const verts = rawVerts.map(([x, y, z]) => {
    const len = Math.hypot(x, y, z);
    return { x: x / len, y: y / len, z: z / len };
  });

  const edges = [];
  for (let i = 0; i < verts.length; i++) {
    for (let j = i + 1; j < verts.length; j++) {
      const d = Math.hypot(
        verts[i].x - verts[j].x,
        verts[i].y - verts[j].y,
        verts[i].z - verts[j].z
      );
      if (d < 1.15) {
        edges.push([i, j]);
      }
    }
  }

  // Secondary geodesic mid-points for denser wireframe feel (matches reference sphere)
  const midCache = new Map();
  function midpoint(a, b) {
    const key = a < b ? `${a}-${b}` : `${b}-${a}`;
    if (midCache.has(key)) return midCache.get(key);
    const v = {
      x: (verts[a].x + verts[b].x) * 0.5,
      y: (verts[a].y + verts[b].y) * 0.5,
      z: (verts[a].z + verts[b].z) * 0.5,
    };
    const l = Math.hypot(v.x, v.y, v.z);
    v.x /= l; v.y /= l; v.z /= l;
    const idx = verts.length;
    verts.push(v);
    midCache.set(key, idx);
    return idx;
  }

  // Subdivide once into fine geodesic lattice
  const faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  const subEdgeSet = new Set();
  const subEdges = [];
  function addSubEdge(u, v) {
    const key = u < v ? `${u}-${v}` : `${v}-${u}`;
    if (!subEdgeSet.has(key)) {
      subEdgeSet.add(key);
      subEdges.push([u, v]);
    }
  }
  for (const [a, b, c] of faces) {
    const ab = midpoint(a, b);
    const bc = midpoint(b, c);
    const ca = midpoint(c, a);
    addSubEdge(a, ab); addSubEdge(ab, b);
    addSubEdge(b, bc); addSubEdge(bc, c);
    addSubEdge(c, ca); addSubEdge(ca, a);
    addSubEdge(ab, bc); addSubEdge(bc, ca); addSubEdge(ca, ab);
  }

  // Inner sphere particles (Fibonacci spiral distribution)
  const particles = [];
  const N_PARTICLES = 170;
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < N_PARTICLES; i++) {
    const y = 1 - (i / (N_PARTICLES - 1)) * 2;
    const radius = Math.sqrt(1 - y * y);
    const theta = goldenAngle * i;
    const rScale = 0.48 + ((i * 37) % 19) * 0.006;
    particles.push({
      x: Math.cos(theta) * radius * rScale,
      y: y * rScale,
      z: Math.sin(theta) * radius * rScale,
      size: 0.9 + ((i * 13) % 7) * 0.16,
    });
  }

  function rotatePoint(p, ax, ay) {
    // Rotate around Y then X
    const cosY = Math.cos(ay), sinY = Math.sin(ay);
    const x1 = p.x * cosY - p.z * sinY;
    const z1 = p.x * sinY + p.z * cosY;
    const cosX = Math.cos(ax), sinX = Math.sin(ax);
    const y2 = p.y * cosX - z1 * sinX;
    const z2 = p.y * sinX + z1 * cosX;
    return { x: x1, y: y2, z: z2 };
  }

  class NeuralBrainCanvas {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.state = "idle";
      this.level = 0;
      this.smoothLevel = 0;
      this.ax = 0.35;
      this.ay = 0;
      this.phase = 0;
      this.lastFrame = 0;
      this.running = true;
      this.rafId = null;

      this._onVisibility = () => {
        if (document.hidden) {
          this.pause();
        } else {
          this.resume();
        }
      };
      document.addEventListener("visibilitychange", this._onVisibility);
      this._loop = this._loop.bind(this);
      this.rafId = requestAnimationFrame(this._loop);
    }

    setState(state, level) {
      this.state = state || "idle";
      this.level = Math.max(0, Math.min(1, Number(level) || 0));
    }

    pause() {
      this.running = false;
      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
    }

    resume() {
      if (this.running) return;
      this.running = true;
      this.lastFrame = performance.now();
      this.rafId = requestAnimationFrame(this._loop);
    }

    _loop(now) {
      if (!this.running || document.hidden) {
        this.rafId = null;
        return;
      }
      if (now - this.lastFrame >= FRAME_MS) {
        this.lastFrame = now;
        this._draw(now * 0.001);
      }
      this.rafId = requestAnimationFrame(this._loop);
    }

    _draw(t) {
      const canvas = this.canvas;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(220, Math.floor(rect.width));
      const h = Math.max(180, Math.floor(rect.height));
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }

      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      this.smoothLevel += (this.level - this.smoothLevel) * 0.28;

      let rotSpeedY = 0.0065;
      let rotSpeedX = 0.0022;
      let pulseScale = 1 + Math.sin(t * 1.4) * 0.014;
      let edgeBaseAlpha = 0.22;
      let nodeBaseAlpha = 0.65;

      if (this.state === "listening") {
        rotSpeedY = 0.011 + this.smoothLevel * 0.014;
        pulseScale = 1 + this.smoothLevel * 0.12 + Math.sin(t * 4) * 0.018;
        edgeBaseAlpha = 0.28 + this.smoothLevel * 0.35;
        nodeBaseAlpha = 0.8 + this.smoothLevel * 0.2;
      } else if (this.state === "thinking") {
        rotSpeedY = 0.022;
        rotSpeedX = 0.008;
        pulseScale = 1.03 + Math.sin(t * 5) * 0.02;
        edgeBaseAlpha = 0.24;
      } else if (this.state === "speaking") {
        const wave = 0.5 + 0.5 * Math.sin(t * 11) * Math.cos(t * 4.3);
        rotSpeedY = 0.012;
        pulseScale = 1 + wave * 0.075;
        edgeBaseAlpha = 0.32 + wave * 0.25;
        nodeBaseAlpha = 0.85;
      }

      this.ay += rotSpeedY;
      this.ax += rotSpeedX;
      this.phase += 0.08;

      const cx = w * 0.5;
      const cy = h * 0.5;
      const R = Math.min(w, h) * 0.37 * pulseScale;

      // Subtle inner glass orb aura
      const grad = ctx.createRadialGradient(cx - R * 0.18, cy - R * 0.2, R * 0.08, cx, cy, R * 0.78);
      grad.addColorStop(0, "rgba(255, 255, 255, 0.10)");
      grad.addColorStop(0.58, "rgba(255, 255, 255, 0.03)");
      grad.addColorStop(1, "rgba(255, 255, 255, 0.0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 0.78, 0, Math.PI * 2);
      ctx.fill();

      // Inner translucent glass boundary ring
      ctx.strokeStyle = "rgba(255, 255, 255, 0.10)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 0.65, 0, Math.PI * 2);
      ctx.stroke();

      // Listening ripple halo
      if (this.state === "listening" && this.smoothLevel > 0.04) {
        ctx.strokeStyle = `rgba(255, 255, 255, ${0.08 + this.smoothLevel * 0.25})`;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, cy, R * (1.06 + this.smoothLevel * 0.18), 0, Math.PI * 2);
        ctx.stroke();
      }

      // Inner particle sphere (opposite slow drift)
      for (let i = 0; i < particles.length; i++) {
        const rp = rotatePoint(particles[i], -this.ax * 0.7, -this.ay * 1.15);
        const depth = (rp.z + 0.65) / 1.3;
        const alpha = Math.max(0.08, Math.min(0.85, 0.15 + depth * 0.65));
        const px = cx + rp.x * R;
        const py = cy + rp.y * R;
        ctx.fillStyle = `rgba(236, 239, 246, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(px, py, particles[i].size * (0.7 + depth * 0.45), 0, Math.PI * 2);
        ctx.fill();
      }

      // Project outer wireframe vertices
      const projected = verts.map((v) => {
        const r = rotatePoint(v, this.ax, this.ay);
        const persp = 2.6 / (2.6 - r.z * 0.75);
        return {
          x: cx + r.x * R * persp,
          y: cy + r.y * R * persp,
          z: r.z,
        };
      });

      // Draw wireframe edges
      const activeSeq = this.state === "thinking" ? Math.floor((t * 28) % subEdges.length) : -1;
      ctx.lineWidth = 0.85;
      for (let i = 0; i < subEdges.length; i++) {
        const [aIdx, bIdx] = subEdges[i];
        const a = projected[aIdx];
        const b = projected[bIdx];
        const zAvg = (a.z + b.z) * 0.5;
        let alpha = edgeBaseAlpha * (0.45 + (zAvg + 1) * 0.45);
        if (this.state === "thinking") {
          const dist = Math.abs(i - activeSeq);
          if (dist < 10) {
            alpha = Math.min(0.95, alpha + (1 - dist / 10) * 0.65);
          }
        }
        ctx.strokeStyle = `rgba(228, 232, 240, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }

      // Draw glowing wireframe vertices
      for (let i = 0; i < projected.length; i++) {
        const p = projected[i];
        const front = (p.z + 1) * 0.5;
        const alpha = Math.max(0.15, Math.min(1, nodeBaseAlpha * (0.35 + front * 0.75)));
        const r = (i < 12 ? 2.2 : 1.35) * (0.75 + front * 0.45) * (this.state === "listening" ? 1 + this.smoothLevel * 0.5 : 1);
        ctx.fillStyle = `rgba(246, 248, 252, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.restore();
    }
  }

  window.AideNeuralBrain = NeuralBrainCanvas;
})();

