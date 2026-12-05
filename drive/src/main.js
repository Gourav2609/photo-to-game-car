// Jimny drive test: Rapier's ray-cast vehicle moves the body; the rig draws axles, springs, dampers and wheels from it.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { loadRiggedCar } from '../../kit/threejs/rigged-car.js';
import { initPhysics, createWorld, createCar, stepCar, forwardSpeed, wheelState, STEP, WHEELS, JIMNY } from './vehicle.js';
import { buildWorld } from './world.js';

const Q = new URLSearchParams(location.search);
if (Q.has('nohud')) document.body.classList.add('nohud');

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x9fb4c4);
scene.fog = new THREE.Fog(0x9fb4c4, 90, 320);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
scene.environmentIntensity = 0.55;
const sun = new THREE.DirectionalLight(0xfff2dd, 2.6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 60 });
sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target, new THREE.HemisphereLight(0xcfe0ee, 0x6b6257, 0.7));

// ground: tarmac with a 1 m grid, so speed and body movement can be read against it
{
  const c = document.createElement('canvas'); c.width = c.height = 512; const g = c.getContext('2d');
  g.fillStyle = '#3f4347'; g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 2600; i++) { const v = 50 + Math.random() * 45; g.fillStyle = `rgba(${v},${v},${v + 3},.5)`; g.fillRect(Math.random() * 512, Math.random() * 512, 1.5, 1.5); }
  g.strokeStyle = 'rgba(255,255,255,.3)'; g.lineWidth = 2; g.strokeRect(0, 0, 512, 512);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(800, 800); t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace;
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), new THREE.MeshStandardMaterial({ map: t, roughness: 0.92 }));
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
  scene.userData.ground = ground;
}

const camera = new THREE.PerspectiveCamera(46, 1, 0.1, 600);
function resize() { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); }
addEventListener('resize', resize); resize();

await initPhysics();
const world = createWorld();
const world_ = buildWorld(world, THREE, scene);
const view = await loadRiggedCar(`/car/${Q.get('car') || 'jimny_h35'}.glb`);
// the physics car takes its wheel places and tyre size from the car shown, so tyres stand on the ground they are drawn on
const R_ = view.rig;
const SPEC = R_ && R_.axles ? { ...JIMNY, track: R_.track, front: R_.axles.F.centre[2], rear: R_.axles.R.centre[2], radius: R_.radius } : JIMNY;
const car = createCar(world, SPEC, { x: 0, y: 0.05, z: 0 });
scene.add(view.root);
document.getElementById('load').remove();

// ---- input
const keys = new Set();
addEventListener('keydown', (e) => {
  if (e.repeat) return;
  keys.add(e.code);
  if (e.code === 'KeyX') view.setXray(!view.xray);
  if (e.code === 'KeyC') camMode = (camMode + 1) % CAMS.length;
  if (e.code === 'Digit4') car.fourWD = !car.fourWD;
  if (e.code === 'KeyR') reset();
  if (e.code === 'KeyT') reset(true);
  if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('blur', () => keys.clear());
const held = (...c) => c.some((k) => keys.has(k));
function readInput() {
  const up = held('KeyW', 'ArrowUp'), down = held('KeyS', 'ArrowDown'), v = forwardSpeed(car);
  const input = { throttle: 0, brake: 0, steer: (held('KeyA', 'ArrowLeft') ? 1 : 0) - (held('KeyD', 'ArrowRight') ? 1 : 0), handbrake: held('Space') ? 1 : 0 };
  if (up) { if (v < -0.5) input.brake = 1; else input.throttle = 1; }
  if (down) { if (v > 0.5) input.brake = 1; else input.throttle = -1; }
  return input;
}
// R: back on its wheels where it is. T (or falling off the ground): back to the start.
function reset(home = false) {
  const p = home ? { x: 0, z: 0 } : car.body.translation(), q = car.body.rotation();
  const heading = home ? 0 : Math.atan2(2 * (q.x * q.z + q.w * q.y), 1 - 2 * (q.x * q.x + q.y * q.y));
  car.body.setTranslation({ x: p.x, y: 0.4, z: p.z }, true);
  car.body.setRotation({ x: 0, y: Math.sin(heading / 2), z: 0, w: Math.cos(heading / 2) }, true);
  car.body.setLinvel({ x: 0, y: 0, z: 0 }, true); car.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
}

// ---- camera: follow behind, low at the side (to watch the suspension), close on a front wheel, or from above
const CAMS = [
  { name: 'follow', at: [0, 1.9, -6.2], look: [0, 0.9, 1.5], turn: true },
  { name: 'low side', at: [4.6, 0.55, 0.6], look: [0, 0.55, 0.2], turn: true },
  { name: 'front wheel', at: [2.3, 0.45, 2.6], look: [0.5, 0.4, 1.2], turn: true },
  { name: 'front low', at: [0.2, 0.22, 4.4], look: [0, 0.4, 0], turn: true },
  { name: 'above', at: [0, 9, -7], look: [0, 0, 2], turn: true },
];
let camMode = +(Q.get('cam') || 0), orbit = 0, orbitV = 0, dragging = null;
const camPos = new THREE.Vector3(0, 2, -7), camLook = new THREE.Vector3(), tmp = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), yawQ = new THREE.Quaternion();
renderer.domElement.addEventListener('pointerdown', (e) => { dragging = [e.clientX, e.clientY]; });
addEventListener('pointerup', () => { dragging = null; });
addEventListener('pointermove', (e) => { if (!dragging) return; orbit -= (e.clientX - dragging[0]) * 0.006; orbitV = Math.max(-0.3, Math.min(1.1, orbitV + (e.clientY - dragging[1]) * 0.004)); dragging = [e.clientX, e.clientY]; });
function placeCamera(dt, snap = false) {
  const c = CAMS[camMode], p = car.body.translation(), q = car.body.rotation();
  // follow the car's heading only (not its pitch and roll), so the body's movement shows against a steady view
  const heading = Math.atan2(2 * (q.x * q.z + q.w * q.y), 1 - 2 * (q.x * q.x + q.y * q.y));
  yawQ.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, heading + orbit);
  tmp.set(c.at[0], c.at[1] + orbitV * 3, c.at[2]).applyQuaternion(yawQ).add(p);
  const k = snap ? 1 : 1 - Math.exp(-dt * (camMode === 0 ? 5 : 12));
  camPos.lerp(tmp, k);
  if (camPos.y < 0.12) camPos.y = 0.12;
  tmp.set(c.look[0], c.look[1], c.look[2]).applyQuaternion(yawQ).add(p);
  camLook.lerp(tmp, snap ? 1 : 1 - Math.exp(-dt * 14));
  camera.position.copy(camPos); camera.lookAt(camLook);
}

// ---- drawing the car from the physics
const lift = {}, spin = {};
function draw() {
  const p = car.body.translation(), q = car.body.rotation();
  WHEELS.forEach((n, i) => { const w = wheelState(car, i); lift[n] = car.restLength - w.length; spin[n] = w.spin * spinSign; });
  view.update({ position: p, quaternion: q, lift, steer: car.steer, spin });
  sun.target.position.set(p.x, 0, p.z); sun.position.set(p.x + 9, 22, p.z - 6);
  scene.userData.ground.position.set(Math.round(p.x), 0, Math.round(p.z));      // the drawn ground follows in whole metres, so its grid stays put
  if (p.y < -20) reset(true);
}
const spinSign = 1;

// ---- HUD
const hudSpeed = document.getElementById('speed'), hudLean = document.getElementById('lean'), hudSprings = document.getElementById('springs');
const bars = {};
for (const n of WHEELS) { const d = document.createElement('div'); d.className = 'w'; d.innerHTML = `<span>${n}</span><div class="bar"><i></i></div>`; hudSprings.appendChild(d); bars[n] = d.querySelector('.bar'); }
function hud() {
  const q = car.body.rotation();
  const pitch = Math.asin(Math.max(-1, Math.min(1, 2 * (q.y * q.z - q.w * q.x)))) * 57.3;
  hudSpeed.firstChild.nodeValue = Math.round(Math.abs(forwardSpeed(car)) * 3.6);
  hudLean.textContent = `lean ${(car.lean || 0).toFixed(1)}°  nose ${pitch.toFixed(1)}°  ${car.fourWD ? '4WD' : '2WD'}  ${CAMS[camMode].name}`;
  WHEELS.forEach((n, i) => {
    const w = wheelState(car, i), v = Math.max(-1, Math.min(1, (car.restLength - w.length) / JIMNY.bump));      // +1 = on the bump stop
    const el = bars[n].firstChild; el.style.left = v >= 0 ? '50%' : `${50 + v * 50}%`; el.style.width = `${Math.abs(v) * 50}%`;
    bars[n].classList.toggle('off', !w.contact);
  });
}

// ---- loop: fixed physics steps, drawn every frame
let last = performance.now(), acc = 0, auto = null, frozen = false;
function loopOnce(now) {
  if (frozen) { last = now; return; }
  const dt = Math.min(0.1, (now - last) / 1000); last = now; acc += dt;
  while (acc >= STEP) { stepCar(car, auto || readInput()); acc -= STEP; }
  draw(); placeCamera(dt); hud();
  renderer.render(scene, camera);
}
function frame(now) { loopOnce(now); requestAnimationFrame(frame); }
draw(); placeCamera(0, true);
requestAnimationFrame(frame);

// test hooks: step exactly n physics steps with a fixed input and draw once (works with the page hidden)
window.__drive = {
  car, view, world, JIMNY, SPEC, STEP,
  advance(n, input = { throttle: 0, brake: 0, steer: 0, handbrake: 0 }) { for (let i = 0; i < n; i++) stepCar(car, { handbrake: 0, brake: 0, steer: 0, throttle: 0, ...input }); draw(); placeCamera(1, true); hud(); renderer.render(scene, camera); return this.state(); },
  hold(input) { auto = input; },
  cam(i) { camMode = i; placeCamera(1, true); },
  state() { const p = car.body.translation(); return { x: +p.x.toFixed(3), y: +p.y.toFixed(3), z: +p.z.toFixed(3), kmh: +(forwardSpeed(car) * 3.6).toFixed(1), lean: +(car.lean || 0).toFixed(2),
    lift: Object.fromEntries(WHEELS.map((n) => [n, +lift[n].toFixed(3)])), contact: WHEELS.map((n, i) => +wheelState(car, i).contact).join(''), triangles: view.triangles }; },
  reset,
  go() { frozen = false; },
  // save full-size pictures of named views by posting them to a local receiver (for check sheets)
  async shots(url, views) {
    const done = [];
    for (const [name, cam, plain = true] of views) {
      this.photoCam(cam, plain);
      const r = await fetch(`${url}/save/${name}.png`, { method: 'POST', headers: { 'Content-Type': 'text/plain' }, body: renderer.domElement.toDataURL('image/png') });
      if (r.ok) done.push(name);
    }
    return done;
  },
  // look at the car from where the photo was taken (pass the solved camera: place, aim point, view angle, picture shape)
  photoCam({ at, to, fov, aspect }, plain = true) {
    frozen = true; draw();
    const w = Math.min(innerWidth, 1600), h = Math.round(w / aspect);
    renderer.setSize(w, h); camera.aspect = aspect; camera.fov = fov; camera.updateProjectionMatrix();
    camera.position.set(...at); camera.lookAt(...to);
    if (plain) { scene.background = new THREE.Color(0xffffff); scene.fog = null; scene.userData.ground.visible = false; for (const m of world_.meshes) m.visible = false; }
    renderer.render(scene, camera);
  },
  // run the page's own loop for `seconds` as if frames arrived every 1/60 s (for when the page is not on screen)
  run(seconds) { for (let i = 0; i < seconds * 60; i++) loopOnce(last + 1000 / 60); return this.state(); },
  // draw the car with made-up wheel heights and steering, without stepping the physics (for checking the rig)
  pose(lift, steer = 0) { frozen = true; const p = car.body.translation(), q = car.body.rotation(); view.update({ position: p, quaternion: q, lift, steer, spin }); placeCamera(1, true); renderer.render(scene, camera); },
};
