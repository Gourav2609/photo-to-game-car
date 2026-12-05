// A rigged car for a three.js game: body, four wheels, and at each end a solid axle with coil springs and
// dampers that move. Loads the pair of files made by kit/rig/rig_car.py (<car>.glb and <car>.json).
// Frame: metres, +Y up, nose toward +Z, the car's left toward +X.
//
//   import { loadRiggedCar } from './rigged-car.js';
//   const car = await loadRiggedCar('car/jimny_rig.glb');
//   scene.add(car.root);
//   // each frame, from your physics:
//   car.update({ position, quaternion,              // where the body is
//                lift: { FL, FR, RL, RR },          // how far each wheel centre is above where it sits at rest (metres)
//                steer,                             // front wheels, radians, positive = left
//                spin: { FL, FR, RL, RR } });       // how far each wheel has turned, radians, positive = rolling forward
//
// A solid axle joins the two wheels of a pair: it sits midway between them and tilts by their height difference;
// the wheels tilt with it. Each spring is stretched between its seat on the axle and its mount on the body; each
// damper's tube follows the axle and its rod follows the body.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const KEYS = ['FL', 'FR', 'RL', 'RR'];
const UP = new THREE.Vector3(0, 1, 0);
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);

export async function loadRiggedCar(url, { loader = new GLTFLoader(), maxDroop = 0.12, maxBump = 0.11, lining = true, steerRatio = 14 } = {}) {
  const [gltf, rig] = await Promise.all([loader.loadAsync(url), fetch(url.replace(/\.glb$/, '.json')).then((r) => r.json())]);
  const find = (name) => {
    const o = gltf.scene.getObjectByName(name);
    if (!o) throw new Error(`rigged car is missing the part "${name}"`);
    return o;
  };
  const root = new THREE.Group();
  const body = find('body');
  root.add(body);
  const cabin = gltf.scene.getObjectByName('cabin');          // seats, dashboard... (optional part)
  if (cabin) root.add(cabin);
  // the steering wheel, if the car has one as its own part: it turns about its own axle (the part's local Y),
  // steerRatio times the front wheels' angle
  // a mesh partition is one flat panel with a see-through picture: blended, drawn before the glass, sharp at a slant
  const meshPanel = gltf.scene.getObjectByName('cabin_mesh');
  if (meshPanel) {
    root.add(meshPanel);
    meshPanel.traverse((o) => {
      if (!o.isMesh) return;
      const m = o.material; m.transparent = true; m.depthWrite = false; m.side = THREE.DoubleSide; o.renderOrder = 1;
      if (m.map) { m.map.anisotropy = 8; m.map.needsUpdate = true; }
    });
  }
  const steerWheel = gltf.scene.getObjectByName('steer_wheel');
  let steerWheelRest = null;
  if (steerWheel) { root.add(steerWheel); steerWheelRest = steerWheel.quaternion.clone(); }

  // See-through glass (a material named look_glass with opacity below 1) needs an inside to look into. The body is a
  // thin shell, so its inner side is drawn as a dark lining: outer faces keep their paint, inner faces go dark.
  const shell = [], glass = [];
  body.traverse((o) => { if (o.isMesh) (/^look_glass/.test(o.material.name) ? glass : shell).push(o); });
  const seeThrough = glass.some((o) => o.material.opacity < 1 || o.material.transparent);
  for (const o of glass) {
    const m = o.material;
    if (m.opacity < 1) { m.transparent = true; m.depthWrite = false; m.side = THREE.DoubleSide; o.renderOrder = 2; o.castShadow = false; }
  }
  const linings = [];
  if (lining && seeThrough) {
    const dark = new THREE.MeshStandardMaterial({ color: 0x141416, roughness: 0.95, side: THREE.BackSide, name: 'lining' });
    for (const o of shell) {
      if (/^look_photo/.test(o.material.name)) continue;      // lamps and grille: nothing behind them is seen
      o.material.side = THREE.FrontSide;
      const inner = new THREE.Mesh(o.geometry, dark);
      inner.name = `${o.name}_lining`; inner.userData.lining = true;
      o.add(inner); linings.push(inner);
    }
  }

  const axles = {};
  for (const end of ['F', 'R']) {
    const a = rig.axles[end];
    const group = new THREE.Group();
    group.position.copy(V(a.centre));
    root.add(group);
    const mesh = find(`axle_${end}`);
    mesh.position.set(0, 0, 0);
    group.add(mesh);
    axles[end] = { group, rest: V(a.centre), half: Math.abs(a.wheel_L[0]), wheels: {} };
  }

  const parts = {};
  for (const k of KEYS) {
    const axle = axles[k[0]];
    const sign = k[1] === 'L' ? 1 : -1;
    // steering turns about the axle's up; spin turns about the axle's own line. Separate objects keep them apart.
    const steer = new THREE.Group();
    steer.position.set(sign * axle.half, 0, 0);
    const spin = new THREE.Group();
    const wheel = find(`wheel_${k}`);
    wheel.position.set(0, 0, 0);          // keeps its own turn (right-hand wheels are the same wheel turned round)
    spin.add(wheel);
    steer.add(spin);
    axle.group.add(steer);

    const s = rig.springs[k], d = rig.dampers[k];
    const spring = find(`spring_${k}`);
    spring.position.copy(V(s.axle));
    axle.group.add(spring);
    const lo = find(`damper_${k}_lo`);
    lo.position.copy(V(d.axle));
    axle.group.add(lo);
    const hi = find(`damper_${k}_hi`);
    hi.position.copy(V(d.body));
    root.add(hi);
    parts[k] = { axle, steer, spin, spring, lo, hi, springBody: V(s.body), springAxle: V(s.axle), damperBody: V(d.body), damperAxle: V(d.axle), lift: 0 };
  }

  let triangles = 0;
  root.traverse((o) => {
    if (o.isMesh) {
      const g = o.geometry;
      triangles += (g.index ? g.index.count : g.attributes.position.count) / 3;
      o.castShadow = !o.userData.lining && !/^(look_glass|cabin_mesh)/.test(o.material.name);
      o.receiveShadow = !o.userData.lining;
    }
  });

  const a = new THREE.Vector3(), b = new THREE.Vector3(), q = new THREE.Quaternion(), inv = new THREE.Quaternion();
  const clamp = (v) => Math.max(-maxDroop, Math.min(maxBump, v || 0));

  function update({ position, quaternion, lift = {}, steer = 0, spin = {} } = {}) {
    if (position) root.position.copy(position);
    if (quaternion) root.quaternion.copy(quaternion);
    if (steerWheel) steerWheel.quaternion.copy(steerWheelRest).multiply(q.setFromAxisAngle(UP, steer * steerRatio));
    for (const end of ['F', 'R']) {
      const ax = axles[end];
      const l = clamp(lift[end + 'L']), r = clamp(lift[end + 'R']);
      ax.group.position.set(ax.rest.x, ax.rest.y + (l + r) / 2, ax.rest.z);
      ax.group.rotation.set(0, 0, Math.atan2(l - r, 2 * ax.half));      // left wheel higher = turned about the nose line
      inv.copy(ax.group.quaternion).invert();
      for (const side of ['L', 'R']) {
        const k = end + side, p = parts[k];
        p.lift = side === 'L' ? l : r;
        if (end === 'F') p.steer.rotation.y = steer;
        p.spin.rotation.x = spin[k] || 0;
        // spring: from its seat on the axle to its mount on the body (worked out in the axle's own frame)
        a.copy(p.springBody).sub(ax.group.position).applyQuaternion(inv).sub(p.springAxle);
        p.spring.scale.set(1, a.length(), 1);
        p.spring.quaternion.setFromUnitVectors(UP, a.normalize());
        // damper tube: stands on the axle, points at the body mount
        a.copy(p.damperBody).sub(ax.group.position).applyQuaternion(inv).sub(p.damperAxle).normalize();
        p.lo.quaternion.setFromUnitVectors(UP, a);
        // damper rod: hangs from the body mount, points at the axle mount (worked out in the body's frame)
        b.copy(p.damperAxle).applyQuaternion(ax.group.quaternion).add(ax.group.position);
        a.copy(p.damperBody).sub(b).normalize();
        p.hi.quaternion.setFromUnitVectors(UP, a);
      }
    }
  }

  // see-through body, to watch the axles and springs work
  let xray = false;
  const bodyMats = [];
  body.traverse((o) => { if (o.isMesh && !o.userData.lining) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => bodyMats.push(m)); });
  const solid = bodyMats.map((m) => ({ transparent: m.transparent, opacity: m.opacity, depthWrite: m.depthWrite }));
  function setXray(on) {
    xray = on;
    bodyMats.forEach((m, i) => {
      if (on) { m.transparent = true; m.opacity = 0.22; m.depthWrite = false; } else Object.assign(m, solid[i]);
      m.needsUpdate = true;
    });
    for (const l of linings) l.visible = !on;
    if (cabin) cabin.visible = !on;
    if (steerWheel) steerWheel.visible = !on;
    if (meshPanel) meshPanel.visible = !on;
    body.traverse((o) => { if (o.isMesh && !o.userData.lining) o.castShadow = !on && !/^look_glass/.test(o.material.name); });
  }

  update({});
  return { root, body, rig, parts, axles, triangles: Math.round(triangles), update, setXray, get xray() { return xray; } };
}
