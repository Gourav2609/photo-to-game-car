// Can steering alone tip the car over on flat ground? Step steer and a left-right flick at several speeds.
import { initPhysics, createWorld, createCar, stepCar, forwardSpeed, wheelState, RAPIER, STEP, JIMNY } from '../src/vehicle.js';
await initPhysics();
const tilt = (q) => Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (q.x * q.x + q.z * q.z)))) * 57.3;      // angle of the car's up from straight up
const idle = { throttle: 0, brake: 0, steer: 0, handbrake: 0 };
const over = Object.fromEntries(process.argv.slice(2).map((a) => a.split('=')).map(([k, v]) => [k, +v]));
const spec = { ...JIMNY, ...over, com: { ...JIMNY.com, y: over.comy ?? JIMNY.com.y } };
let bad = 0;
for (const kmh of [40, 60, 80, 100, 148]) for (const kind of ['step', 'flick', 'brake-turn']) {
  const world = createWorld(); world.createCollider(RAPIER.ColliderDesc.cuboid(5000, 0.5, 5000).setTranslation(0, -0.5, 0).setFriction(1));
  const car = createCar(world, spec);
  for (let i = 0; i < 40 / STEP && forwardSpeed(car) < kmh / 3.6; i++) stepCar(car, { ...idle, throttle: 1 });
  let worst = 0, g = 0, air = 0;
  for (let i = 0; i < 5 / STEP; i++) {
    const t = i * STEP;
    const steer = kind === 'flick' ? (t < 0.7 ? 1 : t < 1.6 ? -1 : 1) : 1;
    stepCar(car, { ...idle, steer, brake: kind === 'brake-turn' && t > 0.4 ? 1 : 0, throttle: kind === 'step' ? 0.5 : 0 });
    worst = Math.max(worst, tilt(car.body.rotation())); g = Math.max(g, Math.abs(car.body.angvel().y * forwardSpeed(car)) / 9.81);
    air += [0, 1, 2, 3].filter((k) => !wheelState(car, k).contact).length;
  }
  if (worst > 25) bad++;
  console.log(`${kmh} km/h ${kind.padEnd(10)}: worst lean ${worst.toFixed(1)} deg, side g up to ${g.toFixed(2)}, wheel-steps in the air ${air}${worst > 25 ? '  <-- TIPS' : ''}`);
}
console.log(bad ? `${bad} cases tip over` : 'never tips');
