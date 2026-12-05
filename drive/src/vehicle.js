// A car on Rapier's ray-cast vehicle: one rigid body for the chassis and four wheels, each a ray with its own
// spring and damper. No three.js in here, so the same code runs in the page and in the node tests.
// Frame: metres, +Y up, the car's nose toward +Z, the car's left toward +X. The chassis body's origin is the
// point on the ground under the middle of the car at rest, so a car model made in that frame needs no offset.
import RAPIER from '@dimforge/rapier3d-compat';

export { RAPIER };
export const STEP = 1 / 120;
export const WHEELS = ['FL', 'FR', 'RL', 'RR'];

export async function initPhysics() {
  await RAPIER.init();
}

export function createWorld() {
  const world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
  world.timestep = STEP;
  return world;
}

// Numbers for the Suzuki Jimny model (wheel places and tyre radius are measured from the model itself).
export const JIMNY = {
  mass: 1135,                      // kg, kerb weight plus a driver
  com: { x: 0, y: 0.56, z: 0.12 }, // centre of mass: low, a little ahead of the middle (engine in front)
  box: { hx: 0.76, hy: 0.6, hz: 1.72, y: 1.05, z: 0.1 },     // body collider (bumpers to roof, above the axles)
  inertia: { x: 1300, y: 1400, z: 420 },                     // pitch, yaw, roll (kg m2) of a box this size and mass
  track: 0.709,                    // wheel centre to the car's middle
  front: 1.272, rear: -1.06,       // axle places along the car
  radius: 0.354,
  rest: 0.34,                      // spring's free length (connection point to wheel centre, unloaded)
  bump: 0.10,                      // how far a wheel can rise from where it sits at rest before the bump stop
  bounce: 1.55,                    // body bounce rate on its springs (Hz); the spring rate is set from this
  damping: 0.35,                   // share of critical damping
  grip: 0.95,                      // tyre grip (road tyres on tarmac)
  roll: 0.88,                      // share of the cornering force's roll moment added back (Rapier applies about a tenth by itself)
  leanSoft: 6, leanHard: 13,       // degrees: past leanSoft the added roll moment fades, gone at leanHard, so steering alone cannot tip the car
  maxThrust: 6200,                 // N at the wheels in low gear
  power: 75000,                    // W
  maxBrake: 9500,                  // N total
  maxSteer: 0.6,                   // rad at walking pace
  topSpeed: 41,                    // m/s (about 148 km/h)
};

export function createCar(world, spec = JIMNY, at = { x: 0, y: 0.05, z: 0 }) {
  const body = world.createRigidBody(
    RAPIER.RigidBodyDesc.dynamic().setTranslation(at.x, at.y, at.z).setCanSleep(false)
      .setAdditionalMassProperties(spec.mass, spec.com, spec.inertia, { x: 0, y: 0, z: 0, w: 1 }));
  const b = spec.box;
  const collider = world.createCollider(
    RAPIER.ColliderDesc.cuboid(b.hx, b.hy, b.hz).setTranslation(0, b.y, b.z).setDensity(0).setFriction(0.4), body);
  const vc = world.createVehicleController(body);
  vc.indexUpAxis = 1;
  vc.setIndexForwardAxis = 2;
  // spring rate per kg of car, from the bounce rate: four springs share the car
  const w = 2 * Math.PI * spec.bounce;
  const k = (w * w) / 4;
  const sag = 9.81 / (4 * k);                              // how far the car settles on its springs
  const c = spec.damping * w / 2;                          // damper rate per kg: four dampers, critical = w / 2 each (checked in test/physics.mjs)
  const connY = spec.radius + spec.rest - sag;             // so the wheel centre is at its modelled height at rest
  const places = { FL: [spec.track, spec.front], FR: [-spec.track, spec.front], RL: [spec.track, spec.rear], RR: [-spec.track, spec.rear] };
  WHEELS.forEach((n, i) => {
    const [x, z] = places[n];
    vc.addWheel({ x, y: connY, z }, { x: 0, y: -1, z: 0 }, { x: -1, y: 0, z: 0 }, spec.rest, spec.radius);
    vc.setWheelSuspensionStiffness(i, k);
    vc.setWheelMaxSuspensionTravel(i, sag + spec.bump);       // Rapier's limit is measured from the free length, both ways
    vc.setWheelSuspensionCompression(i, c);
    vc.setWheelSuspensionRelaxation(i, c * 1.3);
    vc.setWheelMaxSuspensionForce(i, spec.mass * 9.81 * 3);
    vc.setWheelFrictionSlip(i, spec.grip);
    vc.setWheelSideFrictionStiffness(i, 1);
  });
  const car = { world, body, collider, vc, spec, connY, sag, k, c, restLength: spec.rest - sag, driveSign: 1, steerSign: 1, steer: 0, fourWD: false, input: { throttle: 0, brake: 0, steer: 0, handbrake: 0 } };
  car.notSelf = (col) => col.handle !== collider.handle;
  return car;
}

// forward speed along the car's nose (m/s)
export function forwardSpeed(car) {
  const v = car.body.linvel(), q = car.body.rotation();
  // the car's +Z axis in the world
  const fx = 2 * (q.x * q.z + q.w * q.y), fy = 2 * (q.y * q.z - q.w * q.x), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  return v.x * fx + v.y * fy + v.z * fz;
}

// One physics step. input: throttle -1..1 (negative = reverse), brake 0..1, steer -1..1 (positive = left), handbrake 0..1
export function stepCar(car, input = car.input) {
  const s = car.spec, vc = car.vc, v = forwardSpeed(car), av = Math.abs(v);
  // steering: less lock at speed, and the wheel takes time to turn
  const lock = s.maxSteer / (1 + (av / 9) ** 2 * 0.9);
  const want = Math.max(-1, Math.min(1, input.steer)) * lock;
  const rate = 2.2 * STEP;
  car.steer += Math.max(-rate, Math.min(rate, want - car.steer));
  // drive: flat thrust in low gear, then limited by power; none past top speed
  let thrust = 0;
  const t = Math.max(-1, Math.min(1, input.throttle));
  if (t > 0 && v < s.topSpeed) thrust = t * Math.min(s.maxThrust, s.power / Math.max(av, 1));
  if (t < 0 && v > -9) thrust = t * s.maxThrust * 0.6;
  const driven = car.fourWD ? [0, 1, 2, 3] : [2, 3];
  const brake = Math.max(0, Math.min(1, input.brake)) * s.maxBrake;
  for (let i = 0; i < 4; i++) {
    vc.setWheelSteering(i, i < 2 ? car.steer * car.steerSign : 0);
    // Rapier brakes a wheel only while its engine force is exactly 0, and the brake is an impulse per step (N s)
    const hold = brake * (i < 2 ? 0.32 : 0.18) + (i >= 2 ? input.handbrake * 4000 : 0);          // more braking on the front
    vc.setWheelEngineForce(i, hold > 0 || !driven.includes(i) ? 0 : (thrust / driven.length) * car.driveSign);
    vc.setWheelBrake(i, hold * STEP);
  }
  // air and rolling drag act on the body, not through the wheels (a wheel with any engine force cannot brake)
  const vel = car.body.linvel(), sp = Math.hypot(vel.x, vel.y, vel.z);
  if (sp > 0.05) {
    const d = (0.5 * 1.2 * 0.75 * sp * sp + 160) * STEP / sp;
    car.body.applyImpulse({ x: -vel.x * d, y: 0, z: -vel.z * d }, true);
  }
  vc.updateVehicle(STEP, undefined, undefined, car.notSelf);
  afterWheels(car);
  car.world.step();
}

// Two things Rapier's vehicle leaves out, added from what its wheels just reported:
// 1. body roll: it puts the tyres' side force almost at the height of the centre of mass, so the body hardly leans.
//    The rest of that roll moment is added here, and the springs then lean the body as they would on a real car.
// 2. bump stops: past its limit a spring just stops getting shorter while the body keeps sinking. A stiff, damped
//    stop takes over there.
function afterWheels(car) {
  const s = car.spec, vc = car.vc, body = car.body, q = body.rotation();
  const f = { x: 2 * (q.x * q.z + q.w * q.y), y: 2 * (q.y * q.z - q.w * q.x), z: 1 - 2 * (q.x * q.x + q.y * q.y) };      // nose
  const u = { x: 2 * (q.x * q.y - q.w * q.z), y: 1 - 2 * (q.x * q.x + q.z * q.z), z: 2 * (q.y * q.z + q.w * q.x) };      // up
  let side = 0;
  const v = body.linvel(), w = body.angvel(), c = body.worldCom();
  const stop = car.restLength - s.bump;
  car.onStop = 0;
  for (let i = 0; i < 4; i++) {
    if (!vc.wheelIsInContact(i)) continue;
    side += vc.wheelSideImpulse(i);
    const h = vc.wheelHardPoint(i), p = vc.wheelContactPoint(i);
    const d = Math.hypot(h.x - p.x, h.y - p.y, h.z - p.z) - s.radius;
    const pen = stop - d;
    if (pen > 0) {
      const r = { x: h.x - c.x, y: h.y - c.y, z: h.z - c.z };
      const pv = { x: v.x + w.y * r.z - w.z * r.y, y: v.y + w.z * r.x - w.x * r.z, z: v.z + w.x * r.y - w.y * r.x };
      const closing = -(pv.x * u.x + pv.y * u.y + pv.z * u.z);
      const force = s.mass * (car.k * 8 * pen + car.c * 4 * Math.max(closing, 0));
      const j = Math.min(force, s.mass * 9.81 * 6) * STEP;
      body.applyImpulseAtPoint({ x: u.x * j, y: u.y * j, z: u.z * j }, h, true);
      car.onStop++;
    }
  }
  let t = -side * s.roll * s.com.y;                      // side impulse is counted toward the car's right
  // a driving aid, not physics: as the body leans further the added moment fades out, so steering on flat ground
  // cannot roll the car over (bumps and ramps still can)
  const lx = 2 * (q.x * q.y + q.w * q.z);                // how far the car's left side is up (sine of the lean)
  const lean = Math.asin(Math.max(-1, Math.min(1, lx))) * 57.2958;
  if (t * lean > 0) t *= Math.max(0, Math.min(1, (s.leanHard - Math.abs(lean)) / (s.leanHard - s.leanSoft)));
  car.lean = lean;
  body.applyTorqueImpulse({ x: f.x * t, y: f.y * t, z: f.z * t }, true);
}

// what the page draws from: per wheel, how long the spring is now, whether the tyre touches, how far it has turned
export function wheelState(car, i) {
  const vc = car.vc;
  return { length: vc.wheelSuspensionLength(i), contact: vc.wheelIsInContact(i), spin: vc.wheelRotation(i), steer: vc.wheelSteering(i),
           force: vc.wheelSuspensionForce(i) };
}
