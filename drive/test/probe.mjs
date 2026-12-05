import { initPhysics, createWorld, createCar, stepCar, forwardSpeed, wheelState, RAPIER, STEP, JIMNY } from '../src/vehicle.js';
await initPhysics();
const world = createWorld(); world.createCollider(RAPIER.ColliderDesc.cuboid(5000, 0.5, 5000).setTranslation(0, -0.5, 0).setFriction(1));
const car = createCar(world, JIMNY, { x: 3, y: 0.05, z: 5 });
const idle = { throttle: 0, brake: 0, steer: 0, handbrake: 0 };
for (let i = 0; i < 240; i++) stepCar(car, idle);
const vc = car.vc; console.log('body at', car.body.translation());
console.log('hard point FL', vc.wheelHardPoint(0), 'contact FL', vc.wheelContactPoint(0), 'conn cs', vc.wheelChassisConnectionPointCs(0), 'len', vc.wheelSuspensionLength(0));
for (let i = 0; i < 6 / STEP; i++) stepCar(car, { ...idle, throttle: forwardSpeed(car) < 11 ? 0.6 : 0.1, steer: i * STEP > 2 ? 0.6 : 0 });
const w = car.body.angvel(), v = forwardSpeed(car);
const side = [0, 1, 2, 3].map((i) => vc.wheelSideImpulse(i)), fwd = [0, 1, 2, 3].map((i) => vc.wheelForwardImpulse(i));
console.log('left turn: yaw rate', w.y.toFixed(3), 'speed', v.toFixed(2), 'm*w*v', (JIMNY.mass * w.y * v).toFixed(0), 'N; side impulses/STEP', side.map((s) => (s / STEP).toFixed(0)).join(' '), 'sum', (side.reduce((a, b) => a + b) / STEP).toFixed(0),
  '; forward', fwd.map((s) => (s / STEP).toFixed(0)).join(' '), 'susp force', [0,1,2,3].map((i) => vc.wheelSuspensionForce(i).toFixed(0)).join(' '));
