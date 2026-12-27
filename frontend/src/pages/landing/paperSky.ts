/**
 * "Paper Sky" hero scene: a procedural, anime-inspired painted sky (one fullscreen shader, no
 * textures), a constellation hand built from real recorded landmarks that fingerspells S-I-G-N,
 * and slow light motes. Loaded lazily, only on the landing page.
 *
 * Performance rules: pixel ratio capped, fewer motes and 30 fps on low-power devices, the loop
 * pauses when the hero is off-screen or the tab is hidden, and reduced-motion renders one still.
 */
import * as THREE from "three";

export interface SkyOptions {
  poses: { label: string; points: number[][] }[];
  reducedMotion: boolean;
  lowPower: boolean;
  onLetter?: (label: string) => void;
}

export interface SkyHandle {
  setActive(active: boolean): void;
  dispose(): void;
}

// MediaPipe hand topology (21 points).
const CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const SKY_VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const SKY_FRAG = /* glsl */ `
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform vec2 uMouse;
varying vec2 vUv;

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  mat2 r = mat2(0.8, -0.6, 0.6, 0.8);
  for (int i = 0; i < 5; i++) { v += a * noise(p); p = r * p * 2.03 + 11.7; a *= 0.5; }
  return v;
}
vec3 skyGradient(float y) {
  vec3 paper = vec3(0.961, 0.957, 0.937);
  vec3 peach = vec3(0.925, 0.835, 0.757);
  vec3 peri  = vec3(0.592, 0.659, 0.949);
  vec3 cob   = vec3(0.243, 0.357, 0.949);
  vec3 deep  = vec3(0.110, 0.192, 0.760);
  vec3 c = mix(paper, peach, smoothstep(0.0, 0.22, y));
  c = mix(c, peri, smoothstep(0.2, 0.48, y));
  c = mix(c, cob, smoothstep(0.45, 0.78, y));
  return mix(c, deep, smoothstep(0.75, 1.0, y));
}
// One painterly cloud bank: stretched fbm, banded vertically, lit from above (bright tops,
// tinted undersides) for the cel-painted look.
vec3 cloudBank(vec3 col, vec2 uv, float aspect, float scale, float speed, float depth, float yc, float h, float seed, vec3 shade, float amount) {
  vec2 p = vec2(uv.x * aspect, uv.y) * scale + vec2(uTime * speed + seed, seed * 0.37) + uMouse * depth;
  float n = fbm(p * vec2(0.55, 1.5));
  float band = smoothstep(yc - h, yc, uv.y) * (1.0 - smoothstep(yc, yc + h * 0.85, uv.y));
  float d = smoothstep(0.47, 0.70, n) * band;
  float lightness = smoothstep(yc - h * 0.9, yc + h * 0.4, uv.y);
  vec3 lit = vec3(1.0, 0.985, 0.955);
  return mix(col, mix(shade, lit, lightness), d * amount);
}
void main() {
  vec2 uv = vUv;
  float aspect = uRes.x / uRes.y;
  vec3 col = skyGradient(uv.y);

  // Low sun glow behind the hills.
  vec2 sunPos = vec2(0.72, 0.30);
  float d = length((uv - sunPos) * vec2(aspect, 1.0));
  col += vec3(1.0, 0.86, 0.66) * 0.32 * exp(-d * 3.0);

  // Very soft god rays from the upper right.
  vec2 rp = uv - vec2(0.86, 1.18);
  float ang = atan(rp.x, -rp.y);
  float rays = pow(max(0.0, sin(ang * 16.0 + sin(uTime * 0.04) * 1.5)), 8.0) * smoothstep(1.3, 0.25, length(rp));
  col += vec3(1.0, 0.95, 0.86) * rays * 0.032;

  // Three cloud banks, far to near (nearer = larger, faster, more mouse parallax).
  col = cloudBank(col, uv, aspect, 2.4, 0.004, 0.008, 0.70, 0.15, 1.7, vec3(0.70, 0.74, 0.95), 0.55);
  col = cloudBank(col, uv, aspect, 1.7, 0.007, 0.018, 0.50, 0.16, 7.3, vec3(0.80, 0.80, 0.96), 0.80);
  col = cloudBank(col, uv, aspect, 1.25, 0.011, 0.032, 0.30, 0.14, 3.1, vec3(0.97, 0.83, 0.76), 0.90);

  // Fine grain to avoid gradient banding.
  col += (hash(uv * uRes + fract(uTime)) - 0.5) * 0.012;
  gl_FragColor = vec4(col, 1.0);
}`;

const POINT_VERT = /* glsl */ `
attribute float aSize;
attribute float aPhase;
uniform float uTime;
uniform float uPixelRatio;
uniform float uTwinkle;
varying float vAlpha;
void main() {
  vAlpha = mix(1.0, 0.45 + 0.55 * sin(uTime * 1.3 + aPhase), uTwinkle);
  gl_PointSize = aSize * uPixelRatio;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const POINT_FRAG = /* glsl */ `
precision mediump float;
uniform vec3 uColor;
varying float vAlpha;
void main() {
  float r = length(gl_PointCoord - 0.5);
  float core = smoothstep(0.22, 0.0, r);
  float halo = smoothstep(0.5, 0.0, r) * 0.45;
  float a = (core + halo) * vAlpha;
  if (a < 0.01) discard;
  gl_FragColor = vec4(uColor, a);
}`;

const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export function createPaperSky(canvas: HTMLCanvasElement, opts: SkyOptions): SkyHandle {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "low-power" });
  const pixelRatio = Math.min(window.devicePixelRatio || 1, opts.lowPower ? 1 : 1.5);
  renderer.setPixelRatio(pixelRatio);

  // --- Sky (fullscreen quad) -------------------------------------------------------------
  const skyScene = new THREE.Scene();
  const skyCam = new THREE.Camera();
  const skyUniforms = {
    uRes: { value: new THREE.Vector2(1, 1) },
    uTime: { value: 0 },
    uMouse: { value: new THREE.Vector2(0, 0) },
  };
  const skyMat = new THREE.ShaderMaterial({ vertexShader: SKY_VERT, fragmentShader: SKY_FRAG, uniforms: skyUniforms, depthTest: false, depthWrite: false });
  skyScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), skyMat));

  // --- Overlay (pixel-space orthographic) ----------------------------------------------------
  const scene = new THREE.Scene();
  const cam = new THREE.OrthographicCamera(0, 1, 1, 0, -10, 10);

  const pointUniforms = (color: string, twinkle: number) => ({
    uTime: skyUniforms.uTime,
    uPixelRatio: { value: pixelRatio },
    uColor: { value: new THREE.Color(color) },
    uTwinkle: { value: twinkle },
  });

  // Hand: 21 glowing joints + bone lines.
  const handPos = new Float32Array(21 * 3);
  const handGeo = new THREE.BufferGeometry();
  handGeo.setAttribute("position", new THREE.BufferAttribute(handPos, 3));
  handGeo.setAttribute("aSize", new THREE.BufferAttribute(new Float32Array(21).map((_, i) => (i === 0 ? 20 : [4, 8, 12, 16, 20].includes(i) ? 16 : 13)), 1));
  handGeo.setAttribute("aPhase", new THREE.BufferAttribute(new Float32Array(21).map((_, i) => i * 0.7), 1));
  const handMat = new THREE.ShaderMaterial({
    vertexShader: POINT_VERT, fragmentShader: POINT_FRAG, uniforms: pointUniforms("#FFF8EC", 0.15),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  scene.add(new THREE.Points(handGeo, handMat));

  const linePos = new Float32Array(CONNECTIONS.length * 2 * 3);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePos, 3));
  const lineMat = new THREE.LineBasicMaterial({ color: "#FFF6E6", transparent: true, opacity: 0.55, depthWrite: false });
  scene.add(new THREE.LineSegments(lineGeo, lineMat));

  // "Constellation dust": small glowing points along every bone so the hand reads clearly
  // (WebGL lines are always 1px wide).
  const DUST_PER = 4;
  const dustCount = CONNECTIONS.length * DUST_PER;
  const dustPos = new Float32Array(dustCount * 3);
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  dustGeo.setAttribute("aSize", new THREE.BufferAttribute(new Float32Array(dustCount).fill(6), 1));
  dustGeo.setAttribute("aPhase", new THREE.BufferAttribute(new Float32Array(dustCount).map((_, i) => i * 0.37), 1));
  const dustMat = new THREE.ShaderMaterial({
    vertexShader: POINT_VERT, fragmentShader: POINT_FRAG, uniforms: pointUniforms("#FFF1DA", 0.5),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  scene.add(new THREE.Points(dustGeo, dustMat));

  // Motes: slow upward drift, twinkle.
  const MOTES = opts.lowPower ? 50 : 110;
  const moteBase = new Float32Array(MOTES * 3);
  const moteSpeed = new Float32Array(MOTES);
  const moteDepth = new Float32Array(MOTES);
  for (let i = 0; i < MOTES; i++) {
    moteBase[i * 3] = Math.random();
    moteBase[i * 3 + 1] = Math.random();
    moteSpeed[i] = 0.004 + Math.random() * 0.012;
    moteDepth[i] = 0.3 + Math.random() * 0.7;
  }
  const motePos = new Float32Array(MOTES * 3);
  const moteGeo = new THREE.BufferGeometry();
  moteGeo.setAttribute("position", new THREE.BufferAttribute(motePos, 3));
  moteGeo.setAttribute("aSize", new THREE.BufferAttribute(new Float32Array(MOTES).map((_, i) => 3 + moteDepth[i] * 5), 1));
  moteGeo.setAttribute("aPhase", new THREE.BufferAttribute(new Float32Array(MOTES).map(() => Math.random() * 6.28), 1));
  const moteMat = new THREE.ShaderMaterial({
    vertexShader: POINT_VERT, fragmentShader: POINT_FRAG, uniforms: pointUniforms("#FFF3DC", 1),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  scene.add(new THREE.Points(moteGeo, moteMat));

  // --- State ---------------------------------------------------------------------------------
  let width = 1, height = 1;
  const pointer = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5, inside: false };
  const offsets = new Float32Array(21 * 2); // smoothed cursor-repulsion offsets
  let poseIndex = 0;
  let poseStart = 0;
  const HOLD = 2.4, MORPH = 0.9;
  let active = true;
  let raf: number | null = null;
  let last = performance.now();
  let elapsed = 0;
  const frameInterval = opts.lowPower ? 1 / 30 : 0;
  let acc = 0;

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    width = Math.max(1, rect.width);
    height = Math.max(1, rect.height);
    renderer.setSize(width, height, false);
    skyUniforms.uRes.value.set(width * pixelRatio, height * pixelRatio);
    cam.right = width;
    cam.top = height;
    cam.updateProjectionMatrix();
  };

  const handLayout = () => {
    const narrow = width < 760;
    return {
      // world y is measured from the bottom; keep the hand above the DOM hills (bottom ~25%)
      cx: width * (narrow ? 0.72 : 0.7),
      cy: height * (narrow ? 0.4 : 0.56),
      size: Math.min(width, height) * (narrow ? 0.15 : 0.26),
    };
  };

  const updateHand = (t: number) => {
    const n = opts.poses.length;
    const local = t - poseStart;
    if (local > HOLD + MORPH) {
      poseStart = t;
      poseIndex = (poseIndex + 1) % n;
      opts.onLetter?.(opts.poses[poseIndex].label);
    }
    const k = easeInOut(Math.min(1, Math.max(0, (t - poseStart - HOLD) / MORPH)));
    const a = opts.poses[poseIndex].points;
    const b = opts.poses[(poseIndex + 1) % n].points;
    const { cx, cy, size } = handLayout();
    const sway = opts.reducedMotion ? 0 : Math.sin(t * 0.6) * 0.04;
    const bob = opts.reducedMotion ? 0 : Math.sin(t * 0.9) * 6;
    const cs = Math.cos(sway), sn = Math.sin(sway);
    const px = pointer.x * width, py = (1 - pointer.y) * height;
    for (let i = 0; i < 21; i++) {
      const x0 = a[i][0] + (b[i][0] - a[i][0]) * k;
      const y0 = a[i][1] + (b[i][1] - a[i][1]) * k;
      // image coords (y down) -> world (y up), rotated by sway
      let x = cx + (x0 * cs - y0 * sn) * size;
      let y = cy - (x0 * sn + y0 * cs) * size + bob;
      // Cursor repulsion (borrowed from concept B): joints ease away from the pointer.
      let ox = 0, oy = 0;
      if (pointer.inside && !opts.reducedMotion) {
        const dx = x - px, dy = y - py, dist = Math.hypot(dx, dy), R = 150;
        if (dist < R && dist > 0.001) {
          const f = Math.pow(1 - dist / R, 2) * 34;
          ox = (dx / dist) * f;
          oy = (dy / dist) * f;
        }
      }
      offsets[i * 2] += (ox - offsets[i * 2]) * 0.12;
      offsets[i * 2 + 1] += (oy - offsets[i * 2 + 1]) * 0.12;
      x += offsets[i * 2];
      y += offsets[i * 2 + 1];
      handPos[i * 3] = x;
      handPos[i * 3 + 1] = y;
    }
    handGeo.attributes.position.needsUpdate = true;
    CONNECTIONS.forEach(([s, e], j) => {
      const sx = handPos[s * 3], sy = handPos[s * 3 + 1], ex = handPos[e * 3], ey = handPos[e * 3 + 1];
      linePos.set([sx, sy, 0, ex, ey, 0], j * 6);
      for (let d = 0; d < DUST_PER; d++) {
        const f = (d + 1) / (DUST_PER + 1);
        dustPos.set([sx + (ex - sx) * f, sy + (ey - sy) * f, 0], (j * DUST_PER + d) * 3);
      }
    });
    lineGeo.attributes.position.needsUpdate = true;
    dustGeo.attributes.position.needsUpdate = true;
  };

  const updateMotes = (t: number) => {
    const mx = (pointer.x - 0.5) * 30, my = (pointer.y - 0.5) * 20;
    for (let i = 0; i < MOTES; i++) {
      const yN = (moteBase[i * 3 + 1] + t * moteSpeed[i]) % 1;
      motePos[i * 3] = moteBase[i * 3] * width + Math.sin(t * 0.3 + i) * 8 - mx * moteDepth[i];
      motePos[i * 3 + 1] = (0.18 + yN * 0.85) * height + my * moteDepth[i];
    }
    moteGeo.attributes.position.needsUpdate = true;
  };

  const handObjects = scene.children.slice(0, 3); // joints, bones, bone dust

  const render = (t: number) => {
    pointer.x += (pointer.tx - pointer.x) * 0.06;
    pointer.y += (pointer.ty - pointer.y) * 0.06;
    skyUniforms.uTime.value = t;
    skyUniforms.uMouse.value.set(pointer.x - 0.5, pointer.y - 0.5);
    // On narrow screens the headline and buttons need the space: show only sky and motes.
    const showHand = width >= 760;
    handObjects.forEach((o) => (o.visible = showHand));
    if (showHand) updateHand(t);
    updateMotes(t);
    renderer.autoClear = true;
    renderer.render(skyScene, skyCam);
    renderer.autoClear = false;
    renderer.render(scene, cam);
  };

  const loop = (now: number) => {
    raf = requestAnimationFrame(loop);
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (frameInterval) {
      acc += dt;
      if (acc < frameInterval) return;
      acc = 0;
    }
    elapsed += frameInterval || dt;
    render(elapsed);
  };

  const start = () => {
    if (raf !== null || opts.reducedMotion) return;
    last = performance.now();
    raf = requestAnimationFrame(loop);
  };
  const stop = () => {
    if (raf !== null) cancelAnimationFrame(raf);
    raf = null;
  };

  const onPointer = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    pointer.tx = (e.clientX - rect.left) / rect.width;
    pointer.ty = (e.clientY - rect.top) / rect.height;
    pointer.inside = pointer.tx >= 0 && pointer.tx <= 1 && pointer.ty >= 0 && pointer.ty <= 1;
  };
  const onVisibility = () => (document.hidden ? stop() : active && start());
  const ro = new ResizeObserver(() => {
    resize();
    if (opts.reducedMotion || raf === null) render(elapsed || 4);
  });

  resize();
  ro.observe(canvas);
  window.addEventListener("pointermove", onPointer, { passive: true });
  document.addEventListener("visibilitychange", onVisibility);
  opts.onLetter?.(opts.poses[0].label);
  if (opts.reducedMotion) render(4); // a single, still frame
  else start();

  return {
    setActive(a: boolean) {
      active = a;
      if (a && !document.hidden) start();
      else stop();
    },
    dispose() {
      stop();
      ro.disconnect();
      window.removeEventListener("pointermove", onPointer);
      document.removeEventListener("visibilitychange", onVisibility);
      [handGeo, lineGeo, dustGeo, moteGeo].forEach((g) => g.dispose());
      [skyMat, handMat, lineMat, dustMat, moteMat].forEach((m) => m.dispose());
      renderer.dispose();
    },
  };
}
