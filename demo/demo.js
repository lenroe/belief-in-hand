// Interactive demo: the trained agent (FMDPF + policy, exported from the PyTorch implementation to
// ONNX) controls a MuJoCo (WebAssembly) simulation of the hand.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import * as ort from "onnxruntime-web/wasm";
import loadMujoco from "../vendor/mujoco/mujoco.js";

const BASE = new URL(".", import.meta.url);
const GRAPHS = ["conditioning", "dynamics", "flow_init", "flow_step", "policy"];

// --- constants of the task and controller -------------------------------------------------------
const MIN_OUTLINE_EDGE = 0.15; // length of the sharp edges of a shape relative to its size, to draw it as an outline
const N = 20, N_FRAMES = 5; // particles, frames per observation
const SUBSTEPS = 20, FRAME_EVERY = 4, SIM_DT = 0.005, FILTER_TIME = 0.5;
const ANGLE_THRESHOLD = 0.4, DROP_DISTANCE = 0.15;
const GOAL_POS_RANGE = 0.04; // goal positions of training: within this distance of the nominal object position, per axis
// The hand comes with the exported object: { num_joints, actuated, q_ref, ctrl_low, ctrl_high,
// max_error, goal_center }. State of n joints, m of them actuated (Hand.state):
// q n | object position 3 | rotation 9 (row-major) | joint velocities n | object velocity 6 | joint targets m
const layout = ({ num_joints: n, actuated }) => ({ n, m: actuated.length, pos: n, rot: n + 3, qd: n + 12, vel: 2 * n + 12, target: 2 * n + 18, size: 2 * n + 18 + actuated.length });
const ENVIRONMENT_LIGHT = 0.75, KEY_LIGHT = 2.2, KEY_LIGHT_POSITION = [-0.35, 0.45, 0.1]; // key light in the camera frame [m]
const FLOOR_HEIGHT = -0.13; // of the floor that shows the shadow, below where a dropped object is reset [m]
const HANDLE_COLORS = [0xd9534a, 0x3d9a5c, 0x3b74d6, 0xf2b01d]; // x, y, z axis of the goal handles, and the one in use
const CAMERAS = { // [position, target] of the initial view
  hand2: [[-0.44, 0.52, 0.34], [0.02, 0.02, 0.125]],
  sharpa: [[0.30, 0.42, -0.16], [0.02, 0.04, 0.03]], // from below: the hand holds the object palm-down
  wuji: [[0.30, 0.42, -0.16], [0.02, 0.04, 0.03]],
};

const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
const randn = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

function quatToMat([w, x, y, z]) { // row-major
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
          2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
          2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}
function matToQuat(m) { // -> [w, x, y, z]
  const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1));
  return [q.w, q.x, q.y, q.z];
}
function randomRotation() {
  const q = [randn(), randn(), randn(), randn()], n = Math.hypot(...q);
  return quatToMat(q.map((v) => v / n));
}
function rotationAngle(a, b) { // geodesic distance between two row-major rotation matrices
  let trace = 0;
  for (let i = 0; i < 9; i++) trace += a[i] * b[i];
  return Math.acos(clamp((trace - 1) / 2, -1, 1));
}
// the 24 rotations of the cube (evaluation goals of the paper)
const ROT24 = [];
for (const p of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
  for (let s = 0; s < 8; s++) {
    const m = new Array(9).fill(0), sign = [s & 1 ? -1 : 1, s & 2 ? -1 : 1, s & 4 ? -1 : 1];
    p.forEach((c, r) => (m[3 * r + c] = sign[r]));
    const det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (det > 0) ROT24.push(m);
  }

// --- simulation: hand with joint impedance controller, joint-angle measurements only ------------------
class HandSim {
  constructor(mujoco, model, data, hand, latency = 0) {
    Object.assign(this, { mujoco, model, data, hand, at: layout(hand) });
    const m = this.at.m;
    this.alpha = SIM_DT / (SIM_DT + FILTER_TIME);
    this.delay = Math.round(latency / SIM_DT); // simulation steps until a new action takes effect
    this.desired = new Float64Array(m); // desired joint angles in effect
    this.target = new Float64Array(m); // low-pass filtered joint targets
    this.frames = new Float32Array(N_FRAMES * 2 * m); // observation y: frames of (measured angles, control errors)
  }
  frame() {
    const q = this.data.qpos, m = this.at.m, f = new Float32Array(2 * m);
    this.hand.actuated.forEach((j, i) => { f[i] = q[j]; f[m + i] = this.target[i] - q[j]; });
    return f;
  }
  setState(s) {
    const { mujoco, model, data, at } = this;
    mujoco.mj_resetData(model, data);
    const qpos = data.qpos, qvel = data.qvel, rot = s.slice(at.rot, at.rot + 9), w = s.slice(at.vel + 3, at.vel + 6);
    for (let i = 0; i < at.n; i++) { qpos[i] = s[i]; qvel[i] = s[at.qd + i]; }
    for (let i = 0; i < 3; i++) {
      qpos[at.n + i] = s[at.pos + i];
      qvel[at.n + i] = s[at.vel + i];
      qvel[at.n + 3 + i] = rot[i] * w[0] + rot[3 + i] * w[1] + rot[6 + i] * w[2]; // angular velocity in the body frame
    }
    matToQuat(rot).forEach((v, i) => (qpos[at.n + 3 + i] = v));
    this.target.set(s.slice(at.target, at.size));
    this.desired.set(this.target);
    mujoco.mj_forward(model, data);
    const f = this.frame();
    for (let k = 0; k < N_FRAMES; k++) this.frames.set(f, f.length * k);
  }
  // track the action (target joint angles relative to q_ref) for one control step of 0.1 s
  advance(action, onSubstep) {
    const { mujoco, model, data } = this, { actuated, q_ref, ctrl_low, ctrl_high, max_error } = this.hand, m = this.at.m;
    for (let k = 0; k < SUBSTEPS; k++) {
      const q = data.qpos, ctrl = data.ctrl;
      if (k === this.delay) for (let i = 0; i < m; i++) this.desired[i] = q_ref[i] + action[i];
      for (let i = 0; i < m; i++) {
        const lo = ctrl_low[i], hi = ctrl_high[i], meas = q[actuated[i]];
        this.target[i] = clamp(this.target[i] + this.alpha * (this.desired[i] - this.target[i]), lo, hi);
        ctrl[i] = clamp(clamp(this.target[i], meas - max_error[i], meas + max_error[i]), lo, hi); // limits the PD torque
      }
      mujoco.mj_step(model, data);
      if ((k + 1) % FRAME_EVERY === 0) {
        this.frames.copyWithin(0, 2 * m);
        this.frames.set(this.frame(), (N_FRAMES - 1) * 2 * m);
      }
      onSubstep();
    }
  }
  objectPose() {
    const q = this.data.qpos, n = this.at.n;
    return { pos: [q[n], q[n + 1], q[n + 2]], rot: quatToMat([q[n + 3], q[n + 4], q[n + 5], q[n + 6]]) };
  }
}

// --- agent: b_t = E(b_{t-1}, a_t, y_t), a_{t+1} = pi(y_t, b_t, g_t) -----------------------------------
class Agent {
  constructor(sessions, hand) {
    Object.assign(this, { s: sessions, hand, at: layout(hand) });
    this.reset();
  }
  reset() {
    this.particles = null; // Float32Array (N, state size)
    this.action = new Float32Array(this.at.m);
  }
  sampleBase() { // flow base distribution: N(0, I), uniform rotations
    const nx = this.at.size, z = new Float32Array(N * nx);
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < nx; j++) z[i * nx + j] = randn();
      z.set(randomRotation(), i * nx + this.at.rot);
    }
    return z;
  }
  async step(y, goal) { // goal: { pos, rot } of the object
    // every tensor gets its own copy of the data: the buffers of the inputs are handed over to the worker
    const t = (data, dims) => new ort.Tensor("float32", Float32Array.from(data), dims);
    const copy = (tensor) => t(tensor.data, tensor.dims);
    const nx = this.at.size;
    const { film } = await this.s.conditioning.run({ y: t(y, [y.length]) });
    const z = t(this.sampleBase(), [N, nx]);
    let out;
    if (this.particles === null) {
      out = await this.s.flow_init.run({ z, film });
    } else {
      const prior = await this.s.dynamics.run({ particles: t(this.particles, [N, nx]), action: t(this.action, [this.at.m]) });
      out = await this.s.flow_step.run({ z, film, mean: prior.mean, var: prior.var });
    }
    const particles = Float32Array.from(out.particles.data);
    const g = [...goal.pos, ...goal.rot, 1, 1, 1, 1]; // with nominal reward weights
    const action = (await this.s.policy.run({ particles: t(particles, [N, nx]), y: t(y, [y.length]), goal: t(g, [16]) })).action.data;
    Object.assign(this, { particles, action });
    return { action, particles };
  }
}

// --- rendering ----------------------------------------------------------------------------------
class View {
  constructor(canvas, model, hand, onGoalEdit) {
    this.at = layout(hand);
    const [position, target] = CAMERAS[hand.name] ?? CAMERAS.hand2;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.shadowMap.enabled = true;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 10);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(...position);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(...target);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 1.5;
    // soft light from all around, and a key light that stays up and to the left of the viewer, so that from any
    // side the shapes are modelled and the fingers cast shadows on the object
    this.scene.environment = new THREE.PMREMGenerator(this.renderer).fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = ENVIRONMENT_LIGHT;
    const key = new THREE.DirectionalLight(0xffffff, KEY_LIGHT);
    key.position.set(...KEY_LIGHT_POSITION);
    key.target.position.set(...target);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -0.4, right: 0.4, bottom: -0.4, top: 0.4, near: 0.05, far: 3 });
    Object.assign(key.shadow, { bias: -0.0002, normalBias: 0.0015, radius: 10 });
    this.camera.add(key);
    this.scene.add(this.camera, key.target);
    // the hand is mounted in the air: its shadow on an otherwise invisible floor shows where it is in space
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new THREE.ShadowMaterial({ opacity: 0.14 }));
    floor.position.z = FLOOR_HEIGHT;
    floor.receiveShadow = true;
    this.scene.add(floor);

    // one mesh per visual geom of the MuJoCo model (groups 0 and 1; group 3 holds the collision hulls)
    const { geom_group, geom_rgba, geom_matid, mat_metallic, mat_roughness, geom_bodyid, geom_pos, geom_quat, jnt_type, jnt_bodyid } = model;
    const objectBody = jnt_bodyid[jnt_type.indexOf(0)]; // the body with the free joint
    const goalBody = model.body_mocapid.findIndex((id) => id >= 0); // the goal marker
    this.geoms = [];
    this.goal = new THREE.Group(); // goal marker: shows the goal orientation next to the hand
    this.home = new THREE.Vector3(...model.body_pos.slice(3 * goalBody, 3 * goalBody + 3));
    this.goal.position.copy(this.home);
    this.scene.add(this.goal);
    const cache = {}, edges = [], surfaces = [];
    for (let g = 0; g < model.ngeom; g++) {
      if (geom_group[g] > 1) continue;
      const geometry = View.geometry(model, g, cache);
      const [r, gr, b, a] = geom_rgba.slice(4 * g, 4 * g + 4);
      // surface finish from the MuJoCo material where it sets one
      const mat = geom_matid[g];
      const metalness = mat >= 0 && mat_metallic[mat] >= 0 ? mat_metallic[mat] : 0.1, roughness = mat >= 0 && mat_roughness[mat] >= 0 ? mat_roughness[mat] : 0.55;
      const material = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace), roughness, metalness, transparent: a < 1, opacity: a, depthWrite: a === 1 });
      const mesh = new THREE.Mesh(geometry, material);
      const [w, x, y, z] = geom_quat.slice(4 * g, 4 * g + 4);
      const local = new THREE.Matrix4().compose(new THREE.Vector3(...geom_pos.slice(3 * g, 3 * g + 3)), new THREE.Quaternion(x, y, z, w), new THREE.Vector3(1, 1, 1)); // geom in its body frame
      if (geom_bodyid[g] === goalBody) {
        mesh.applyMatrix4(local);
        this.goal.add(mesh);
        continue;
      }
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = mesh.receiveShadow = true;
      this.scene.add(mesh);
      this.geoms.push({ id: g, mesh });
      if (geom_bodyid[g] === objectBody) { // shape of the object in its body frame, drawn once per particle
        edges.push(...new THREE.EdgesGeometry(geometry, 25).applyMatrix4(local).attributes.position.array);
        surfaces.push(geometry.clone().applyMatrix4(local));
      }
    }
    this.addGoalHandles(canvas, hand, onGoalEdit);
    // particles are drawn as outlines of the object; shapes without long, straight edges as translucent surfaces
    const wire = new THREE.BufferGeometry();
    wire.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(edges), 3));
    const size = new THREE.Box3().setFromBufferAttribute(wire.attributes.position).getSize(new THREE.Vector3()).length();
    // mean edge length weighted by length, so that the many short edges of a round pin or hole do not count much
    let length = 0, squares = 0;
    for (let i = 0; i < edges.length; i += 6) {
      const l = Math.hypot(edges[i + 3] - edges[i], edges[i + 4] - edges[i + 1], edges[i + 5] - edges[i + 2]);
      length += l; squares += l * l;
    }
    const outline = squares / length > MIN_OUTLINE_EDGE * size;
    this.particles = new THREE.Group();
    for (let i = 0; i < N; i++) {
      const particle = new THREE.Group();
      if (outline) particle.add(new THREE.LineSegments(wire, new THREE.LineBasicMaterial({ color: 0x1d6ff2, transparent: true, opacity: 0.45, depthTest: false })));
      else for (const geometry of surfaces) particle.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: 0x1d6ff2, transparent: true, opacity: 0.07, depthWrite: false })));
      particle.matrixAutoUpdate = false;
      particle.children.forEach((child) => (child.renderOrder = 2));
      this.particles.add(particle);
    }
    this.scene.add(this.particles);
  }
  // Arrows move the goal marker and with it the goal position, by the same offset from the nominal object
  // position and within the range of training; rings rotate it.
  addGoalHandles(canvas, hand, onGoalEdit) {
    const range = new THREE.Vector3(GOAL_POS_RANGE, GOAL_POS_RANGE, GOAL_POS_RANGE);
    const lo = this.home.clone().sub(range), hi = this.home.clone().add(range);
    // shown while the goal is moved: the range around the marker, and in the hand the range with the goal position
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(...range.clone().multiplyScalar(2))), new THREE.LineBasicMaterial({ color: 0x5f6570, transparent: true, opacity: 0.6 }));
    const inHand = box.clone(), dot = new THREE.Mesh(new THREE.SphereGeometry(0.004), new THREE.MeshBasicMaterial({ color: 0x5f6570, depthTest: false }));
    box.position.copy(this.home);
    inHand.position.set(...hand.goal_center);
    dot.position.copy(inHand.position);
    this.limits = new THREE.Group().add(box, inHand, dot);
    this.limits.visible = false;
    this.scene.add(this.limits);

    this.handles = ["translate", "rotate"].map((mode) => {
      const handle = new TransformControls(this.camera, canvas);
      handle.setMode(mode);
      handle.setSpace(mode === "translate" ? "world" : "local");
      handle.setSize(mode === "translate" ? 0.85 : 1.3); // arrows inside the rings
      handle.attach(this.goal);
      handle.setColors(...HANDLE_COLORS);
      // only the arrows and the rings: without the handles for planes, centre and view axis the two sets do not overlap
      const parts = handle.getHelper().children.find((child) => child.isTransformControlsGizmo);
      for (const group of [parts.gizmo[mode], parts.picker[mode]]) group.remove(...group.children.filter((part) => !["X", "Y", "Z"].includes(part.name)));
      handle.addEventListener("objectChange", () => {
        this.goal.position.clamp(lo, hi);
        dot.position.copy(this.goal.position).sub(this.home).add(inHand.position);
        onGoalEdit();
      });
      this.scene.add(handle.getHelper());
      return handle;
    });
    this.handles.forEach((handle, i) => handle.addEventListener("dragging-changed", ({ value }) => {
      this.controls.enabled = this.handles[1 - i].enabled = !value; // one handle at a time, and not the camera
      if (value) onGoalEdit(); // taking hold of a handle counts as setting the goal by hand
      this.limits.visible = value && handle.mode === "translate";
    }));
  }
  goalPose(center) { // goal of the object: { pos, rot (row-major) }
    const { x, y, z, w } = this.goal.quaternion, offset = this.goal.position.clone().sub(this.home);
    return { pos: [center[0] + offset.x, center[1] + offset.y, center[2] + offset.z], rot: quatToMat([w, x, y, z]) };
  }
  setGoalRotation(rot) {
    const [w, x, y, z] = matToQuat(rot);
    this.goal.quaternion.set(x, y, z, w);
  }
  static geometry(model, g, cache) {
    const size = model.geom_size.slice(3 * g, 3 * g + 3), m = model.geom_dataid[g];
    if (model.geom_type[g] === 6) return new THREE.BoxGeometry(2 * size[0], 2 * size[1], 2 * size[2]);
    if (cache[m]) return cache[m];
    // triangles of the mesh with the vertex normals computed by MuJoCo
    const { mesh_vert, mesh_normal, mesh_face, mesh_facenormal, mesh_vertadr, mesh_normaladr, mesh_faceadr, mesh_facenum } = model;
    const n = 3 * mesh_facenum[m], f0 = 3 * mesh_faceadr[m], v0 = 3 * mesh_vertadr[m], n0 = 3 * mesh_normaladr[m];
    const position = new Float32Array(3 * n), normal = new Float32Array(3 * n);
    for (let i = 0; i < n; i++)
      for (let k = 0; k < 3; k++) {
        position[3 * i + k] = mesh_vert[v0 + 3 * mesh_face[f0 + i] + k];
        normal[3 * i + k] = mesh_normal[n0 + 3 * mesh_facenormal[f0 + i] + k];
      }
    cache[m] = new THREE.BufferGeometry();
    cache[m].setAttribute("position", new THREE.BufferAttribute(position, 3));
    cache[m].setAttribute("normal", new THREE.BufferAttribute(normal, 3));
    return cache[m];
  }
  static setPose(object, pos, rot) {
    object.matrix.set(rot[0], rot[1], rot[2], pos[0], rot[3], rot[4], rot[5], pos[1], rot[6], rot[7], rot[8], pos[2], 0, 0, 0, 1);
  }
  show(snapshot) {
    for (const { id, mesh } of this.geoms) View.setPose(mesh, snapshot.xpos.subarray(3 * id, 3 * id + 3), snapshot.xmat.subarray(9 * id, 9 * id + 9));
    if (snapshot.particles) this.particles.children.forEach((line, i) => {
      const p = snapshot.particles.subarray(i * this.at.size, (i + 1) * this.at.size);
      View.setPose(line, p.subarray(this.at.pos, this.at.pos + 3), p.subarray(this.at.rot, this.at.rot + 9));
    });
  }
  render() {
    const canvas = this.renderer.domElement, w = canvas.clientWidth, h = canvas.clientHeight;
    if (w !== this.width || h !== this.height) { // also the first frame of a view on a canvas that already has this size
      Object.assign(this, { width: w, height: h });
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
  dispose() {
    this.handles.forEach((handle) => handle.dispose());
    this.controls.dispose();
    this.renderer.dispose();
  }
}

// --- loading -------------------------------------------------------------------------------------
async function fetchBytes(url, onBytes = () => {}, persist = false) {
  // the networks are kept in the Cache API (their URL carries the export version), everything else in the HTTP cache
  const cache = persist && "caches" in window ? await caches.open("bih-demo-v2").catch(() => null) : null;
  let response = cache && (await cache.match(url));
  const cached = Boolean(response);
  if (!response) response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const reader = response.body.getReader(), chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onBytes(value.length);
  }
  const blob = new Blob(chunks);
  if (cache && !cached) {
    for (const key of await cache.keys()) if (key.url.split("?")[0] === url.split("?")[0]) await cache.delete(key); // outdated version
    cache.put(url, new Response(blob)).catch(() => {});
  }
  return new Uint8Array(await blob.arrayBuffer());
}
const fetchJson = async (path) => (await fetch(new URL(path, BASE), { cache: "no-cache" })).json();

let mujocoModule = null;
async function loadSim(object) {
  const mujoco = (mujocoModule ??= await loadMujoco());
  const files = await Promise.all(object.files.map((f) => fetchBytes(new URL(`assets/${f}`, BASE).href)));
  object.files.forEach((f, i) => {
    const folders = `scene/${f}`.split("/").slice(0, -1);
    folders.forEach((_, k) => { // mkdir -p
      const path = "/" + folders.slice(0, k + 1).join("/");
      if (!mujoco.FS.analyzePath(path).exists) mujoco.FS.mkdir(path);
    });
    mujoco.FS.writeFile(`/scene/${f}`, files[i]);
  });
  const model = mujoco.MjModel.from_xml_path(`/scene/${object.scene}`);
  const data = new mujoco.MjData(model);
  return { sim: new HandSim(mujoco, model, data, object.hand, object.latency), grasps: await fetchJson(`objects/${object.id}/grasps.json`) };
}

async function loadAgent(object, onProgress) {
  // the networks may be hosted elsewhere: "weights" in objects.json is the URL of the folder with the .onnx files
  const manifest = await fetchJson(`objects/${object.id}/manifest.json`);
  const weights = new URL(object.weights ?? `objects/${object.id}/`, BASE);
  const total = Object.values(manifest.files).reduce((a, b) => a + b, 0);
  let loaded = 0;
  const bytes = await Promise.all(GRAPHS.map((g) => fetchBytes(new URL(`${g}.onnx?v=${manifest.version}`, weights).href, (n) => onProgress((loaded += n) / total, "Downloading networks"), true)));
  const sessions = {};
  for (const [i, g] of GRAPHS.entries()) {
    onProgress(1, `Compiling networks (${i + 1}/${GRAPHS.length})`);
    sessions[g] = await ort.InferenceSession.create(bytes[i], { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  }
  return new Agent(sessions, object.hand);
}

/** Objects for which an agent has been exported: [{ id, name, scene, files, latency, hand }]. */
export const listObjects = () => fetchJson("objects.json");

// --- main loop -----------------------------------------------------------------------------------
export async function startDemo({ object, canvas, status, onProgress, autoGoal, showBelief, onGoalEdit }) {
  // The networks run on the CPU, in a worker so that drawing stays smooth. They are evaluated for 20 particles
  // in graphs of many small operations, for which this is about twice as fast as WebGPU.
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  ort.env.wasm.proxy = true;
  onProgress(0, "Loading simulation");
  const { sim, grasps } = await loadSim(object);
  const center = object.hand.goal_center;
  const queue = []; // rendered with a small delay so that motion stays smooth while the networks run
  let generation = 0, stopped = false, speed = 1, reachedTime = 0, droppedTime = 0;
  const view = new View(canvas, sim.model, object.hand, () => { // the user moved or rotated the goal
    reachedTime = 0;
    onGoalEdit();
  });
  const goal = () => view.goalPose(center);

  const snapshot = (particles) => ({ xpos: Float32Array.from(sim.data.geom_xpos), xmat: Float32Array.from(sim.data.geom_xmat), ...sim.objectPose(), particles });
  const newGoal = () => { // another of the 24 evaluation orientations; the goal position stays
    const others = ROT24.filter((r) => rotationAngle(r, goal().rot) > 0.1);
    view.setGoalRotation(others[Math.floor(Math.random() * others.length)]);
    reachedTime = 0;
  };
  let agent = null;
  const reset = () => {
    generation++;
    queue.length = 0;
    sim.setState(grasps[Math.floor(Math.random() * grasps.length)]);
    agent?.reset();
    droppedTime = reachedTime = 0;
    queue.push(snapshot(null));
  };
  newGoal();
  reset();

  let last = performance.now(), cursor = 0, current = null;
  const frame = (now) => {
    if (stopped) return;
    cursor += Math.min(now - last, 100) * speed / (1000 * SIM_DT);
    last = now;
    while (cursor >= 1 && queue.length > 1) { queue.shift(); cursor -= 1; }
    if (queue.length <= 1) cursor = 0;
    if (queue[0] !== current) view.show((current = queue[0]));
    view.particles.visible = showBelief() && Boolean(current.particles);
    const angle = rotationAngle(current.rot, goal().rot);
    status({ angle, reached: angle < ANGLE_THRESHOLD });
    view.render();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  agent = await loadAgent(object, onProgress);
  onProgress(1, null);

  const finished = (async () => {
    while (!stopped) {
      const gen = generation, t0 = performance.now();
      const { action, particles } = await agent.step(sim.frames, goal());
      if (stopped) break;
      if (gen !== generation) { // reset while the networks were running: discard their result
        agent.reset();
        continue;
      }
      sim.advance(action, () => queue.push(snapshot(particles)));

      const { pos, rot } = sim.objectPose();
      reachedTime = rotationAngle(rot, goal().rot) < ANGLE_THRESHOLD ? reachedTime + 0.1 : 0;
      droppedTime = Math.hypot(pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]) > DROP_DISTANCE ? droppedTime + 0.1 : 0;
      if (droppedTime > 1.0) reset();
      else if (autoGoal() && reachedTime > 1.5) newGoal();

      // play back at the rate at which control steps are produced, at most in real time
      const stepMs = performance.now() - t0;
      speed += 0.2 * (Math.min(1, (1000 * SIM_DT * SUBSTEPS) / stepMs) - speed);
      while (!stopped && queue.length > 2 * SUBSTEPS) await new Promise((r) => setTimeout(r, 5));
      await new Promise((r) => setTimeout(r, 0));
    }
    await Promise.all(Object.values(agent.s).map((session) => session.release()));
    sim.data.delete();
    sim.model.delete();
    view.dispose();
  })();

  const stop = () => { // resolves once the networks and the simulation have been released
    stopped = true;
    return finished;
  };
  return { newGoal, reset, stop };
}
