// Drop-in car for a three.js game. Loads a glb made by scripts/make_game_car.py (nodes: body,
// wheel_FL, wheel_FR, wheel_RL, wheel_RR, each wheel's origin at its centre), then each frame turns the
// wheels from the car's speed and steers the front pair. The car faces +Z, +Y is up, units are metres.
//
//   import { loadGameCar } from './game-car.js';
//   const car = await loadGameCar(url);         // or loadGameCar(url, { loader }) to share a GLTFLoader
//   scene.add(car.root);
//   // in your loop, from your physics:
//   car.update(dt, { speed: metresPerSecond, steer: radians, position, quaternion });
//
// position / quaternion are optional; pass them if the car's place comes from your physics body.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const KEYS = ['FL', 'FR', 'RL', 'RR'];

export async function loadGameCar(url, { loader = new GLTFLoader(), maxSteer = 0.42 } = {}) {
  const gltf = await loader.loadAsync(url);
  const root = new THREE.Group();
  root.add(gltf.scene);
  root.updateMatrixWorld(true);

  const wheels = {};
  gltf.scene.traverse((o) => {
    const m = /^wheel_(FL|FR|RL|RR)/.exec(o.name);
    if (m && !wheels[m[1]]) wheels[m[1]] = o;
  });
  const missing = KEYS.filter((k) => !wheels[k]);
  if (missing.length) throw new Error(`game car is missing wheel nodes: ${missing.join(', ')}`);

  // Steering turns a wrapper around the vertical axis; spin turns the wheel itself around its axle.
  // Keeping them on separate objects stops the two rotations from mixing.
  const parts = {};
  for (const k of KEYS) {
    const w = wheels[k];
    const steer = new THREE.Group();
    steer.position.copy(w.position);
    steer.quaternion.copy(w.quaternion);
    w.parent.add(steer);
    steer.add(w);
    w.position.set(0, 0, 0);
    w.quaternion.identity();
    const box = new THREE.Box3().setFromObject(w);
    const size = box.getSize(new THREE.Vector3());
    parts[k] = { steer, spin: w, radius: Math.max(size.y, size.z) / 2, angle: 0 };
  }

  let triangles = 0;
  root.traverse((o) => {
    if (o.isMesh) {
      const g = o.geometry;
      triangles += (g.index ? g.index.count : g.attributes.position.count) / 3;
    }
  });

  function update(dt, { speed = 0, steer = 0, position, quaternion } = {}) {
    if (position) root.position.copy(position);
    if (quaternion) root.quaternion.copy(quaternion);
    const s = Math.max(-maxSteer, Math.min(maxSteer, steer));
    for (const k of KEYS) {
      const p = parts[k];
      p.angle += (speed * dt) / p.radius;     // rolling without slip: distance / radius
      p.spin.rotation.x = p.angle;
      p.steer.rotation.y = k[0] === 'F' ? s : 0;
    }
  }

  return { root, wheels: parts, triangles: Math.round(triangles), update, gltf };
}

// Quick checks for a car file; returns a list of { ok, text } lines. Used by viewer/index.html.
export function checkGameCar(car) {
  const out = [];
  const add = (ok, text) => out.push({ ok, text });
  const box = new THREE.Box3().setFromObject(car.root);
  const size = box.getSize(new THREE.Vector3());
  add(size.z > size.x, `longest side runs along Z (length ${size.z.toFixed(2)} m, width ${size.x.toFixed(2)} m)`);
  add(Math.abs(box.min.y) < 0.05, `sits on the ground (lowest point ${box.min.y.toFixed(3)} m)`);
  const front = (car.wheels.FL.steer.position.z + car.wheels.FR.steer.position.z) / 2;
  const rear = (car.wheels.RL.steer.position.z + car.wheels.RR.steer.position.z) / 2;
  add(front > rear, `front wheels are toward +Z (wheelbase ${(front - rear).toFixed(3)} m)`);
  for (const k of KEYS) {
    const w = car.wheels[k];
    const c = new THREE.Box3().setFromObject(w.spin).getCenter(new THREE.Vector3());
    const pivot = w.steer.getWorldPosition(new THREE.Vector3());
    const off = c.distanceTo(pivot);
    add(off < 0.03, `wheel ${k}: pivot ${(off * 100).toFixed(1)} cm from its centre, radius ${w.radius.toFixed(3)} m`);
  }
  add(car.triangles < 60000, `${car.triangles.toLocaleString()} triangles`);
  return out;
}
