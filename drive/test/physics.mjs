// Box-car checks, no browser: node test/physics.mjs
import { initPhysics, createWorld, createCar, stepCar, forwardSpeed, wheelState, RAPIER, STEP, JIMNY } from '../src/vehicle.js';

await initPhysics();
const euler = (q) => {   // pitch (nose up +), roll (left side up +), heading, in degrees
  const fx = 2 * (q.x * q.z + q.w * q.y), fy = 2 * (q.y * q.z - q.w * q.x), fz = 1 - 2 * (q.x * q.x + q.y * q.y);
  const lx = 1 - 2 * (q.y * q.y + q.z * q.z), ly = 2 * (q.x * q.y + q.w * q.z);
  return { pitch: Math.asin(fy) * 57.3, roll: Math.asin(ly) * 57.3, heading: Math.atan2(fx, fz) * 57.3 };
};
function fresh(signs = {}) {
  const world = createWorld();
  world.createCollider(RAPIER.ColliderDesc.cuboid(5000, 0.5, 5000).setTranslation(0, -0.5, 0).setFriction(1));
  const car = createCar(world);
  Object.assign(car, signs);
  return car;
}
const run = (car, secs, input) => { for (let i = 0; i < secs / STEP; i++) stepCar(car, input); };
const idle = { throttle: 0, brake: 0, steer: 0, handbrake: 0 };

// 1. rest
let car = fresh(); run(car, 3, idle);
let p = car.body.translation(); const ws = [0, 1, 2, 3].map((i) => wheelState(car, i));
console.log('rest: body y', p.y.toFixed(4), 'spring lengths', ws.map((w) => w.length.toFixed(3)).join(' '), 'contacts', ws.map((w) => +w.contact).join(''),
  'wheel centre height', (p.y + car.connY - ws[0].length).toFixed(3), '(model 0.354)', 'pitch', euler(car.body.rotation()).pitch.toFixed(2));
const y0 = p.y; run(car, 2, idle); console.log('rest drift over 2 s (mm):', ((car.body.translation().y - y0) * 1000).toFixed(3), 'speed', forwardSpeed(car).toFixed(4));

// 2. bounce: push down, count the rate
car = fresh(); run(car, 2, idle); car.body.applyImpulse({ x: 0, y: -JIMNY.mass * 0.6, z: 0 }, true);
let ys = []; for (let i = 0; i < 3 / STEP; i++) { stepCar(car, idle); ys.push(car.body.translation().y); }
let cross = []; const mean = ys[ys.length - 1];
for (let i = 1; i < ys.length; i++) if ((ys[i - 1] - mean) * (ys[i] - mean) < 0) cross.push(i * STEP);
console.log('bounce: lowest', (Math.min(...ys) - mean).toFixed(3), 'm; crossings at', cross.slice(0, 5).map((t) => t.toFixed(2)).join(' '),
  cross.length > 2 ? '=> ' + (1 / (cross[2] - cross[0])).toFixed(2) + ' Hz' : '');

// 3. signs
for (const ds of [1, -1]) { car = fresh({ driveSign: ds }); run(car, 1, idle); run(car, 2, { ...idle, throttle: 1 });
  console.log('drive sign', ds, '-> speed', forwardSpeed(car).toFixed(2), 'm/s, z', car.body.translation().z.toFixed(2), 'pitch', euler(car.body.rotation()).pitch.toFixed(2)); }

// 4. steering sign: steer +1 (left) while rolling forward -> the car should head toward +X (its left)
for (const ss of [1, -1]) { car = fresh({ steerSign: ss }); run(car, 1, idle); run(car, 2.5, { ...idle, throttle: 0.5, steer: 0.5 });
  const t = car.body.translation(), e = euler(car.body.rotation());
  console.log('steer sign', ss, '-> x', t.x.toFixed(2), 'heading', e.heading.toFixed(1), 'roll', e.roll.toFixed(2), '(left side up +)'); }

// 5. braking: from about 20 m/s, full brake -> deceleration and nose dip
car = fresh(); run(car, 1, idle); run(car, 6, { ...idle, throttle: 1 }); let v0 = forwardSpeed(car), minPitch = 0, tStop = 0;
for (let i = 0; i < 6 / STEP && forwardSpeed(car) > 0.3; i++) { stepCar(car, { ...idle, brake: 1 }); minPitch = Math.min(minPitch, euler(car.body.rotation()).pitch); tStop = (i + 1) * STEP; }
console.log('brake: from', v0.toFixed(1), 'm/s stopped in', tStop.toFixed(2), 's =>', (v0 / tStop / 9.81).toFixed(2), 'g; nose dip', minPitch.toFixed(2), 'deg');

// 6. top speed and 0-100
car = fresh(); run(car, 1, idle); let t100 = null;
for (let i = 0; i < 60 / STEP; i++) { stepCar(car, { ...idle, throttle: 1 }); if (t100 === null && forwardSpeed(car) > 27.78) t100 = i * STEP; }
console.log('0-100 km/h in', t100?.toFixed(1), 's; speed after 60 s', (forwardSpeed(car) * 3.6).toFixed(0), 'km/h');

// 7. steady turn at 40 km/h, half lock: body roll and whether it stays on its wheels
car = fresh(); run(car, 1, idle); let maxRoll = 0, air = 0;
for (let i = 0; i < 10 / STEP; i++) { const v = forwardSpeed(car); stepCar(car, { ...idle, throttle: v < 11.1 ? 0.6 : 0.1, steer: i * STEP > 3 ? 0.6 : 0 });
  const e = euler(car.body.rotation()); if (i * STEP > 5) { maxRoll = Math.abs(e.roll) > Math.abs(maxRoll) ? e.roll : maxRoll; air += [0, 1, 2, 3].filter((k) => !wheelState(car, k).contact).length; } }
{ const w = car.body.angvel(), v = forwardSpeed(car); console.log('turn left at', (v * 3.6).toFixed(0), 'km/h: roll', maxRoll.toFixed(2), 'deg (left side up + = leaning out of a left turn is -... see sign), yaw rate', w.y.toFixed(2),
  'rad/s, side g', (v * w.y / 9.81).toFixed(2), ', wheel-steps off the ground', air); }

// 8. full lock flick at 80 km/h: does it flip?
car = fresh(); run(car, 1, idle); run(car, 12, { ...idle, throttle: 1 }); let worst = 0;
for (let i = 0; i < 4 / STEP; i++) { stepCar(car, { ...idle, steer: 1 }); worst = Math.max(worst, Math.abs(euler(car.body.rotation()).roll)); }
console.log('full lock at speed: worst roll', worst.toFixed(1), 'deg', worst > 45 ? 'FLIPS' : 'stays up', 'NaN?', Number.isNaN(car.body.translation().x));

// 9. one-wheel bump: a 10 cm block under the left wheels' path, crossed at 10 km/h
car = fresh(); car.world.createCollider(RAPIER.ColliderDesc.cuboid(0.3, 0.05, 0.25).setTranslation(JIMNY.track, 0.05, 6).setFriction(1));
run(car, 1, idle); let lens = { FL: [9, -9], FR: [9, -9], RL: [9, -9], RR: [9, -9] }, rollMax = 0, offs = 0;
for (let i = 0; i < 8 / STEP; i++) { stepCar(car, { ...idle, throttle: forwardSpeed(car) < 2.8 ? 0.35 : 0 }); ['FL', 'FR', 'RL', 'RR'].forEach((n, k) => { const w = wheelState(car, k);
  lens[n][0] = Math.min(lens[n][0], w.length); lens[n][1] = Math.max(lens[n][1], w.length); if (!w.contact) offs++; }); rollMax = Math.max(rollMax, Math.abs(euler(car.body.rotation()).roll)); }
console.log('bump: spring length ranges', Object.entries(lens).map(([n, [a, b]]) => `${n} ${a.toFixed(3)}-${b.toFixed(3)}`).join(', '), '; at rest', car.restLength.toFixed(3), 'stop at', (car.restLength - JIMNY.bump).toFixed(3),
  '; body roll up to', rollMax.toFixed(2), 'deg; wheel-steps off the ground', offs, '; z', car.body.translation().z.toFixed(1));

// 10. landing from a 0.6 m drop: no blow-up
car = fresh(); car.body.setTranslation({ x: 0, y: 0.6, z: 0 }, true); let low = 9, hi = 0;
for (let i = 0; i < 3 / STEP; i++) { stepCar(car, idle); const y = car.body.translation().y; if (i * STEP > 0.3) { low = Math.min(low, y); hi = Math.max(hi, y); } }
console.log('drop from 0.6 m: lowest body', low.toFixed(3), 'highest after', hi.toFixed(3), 'final', car.body.translation().y.toFixed(3), 'NaN?', Number.isNaN(car.body.translation().y));
