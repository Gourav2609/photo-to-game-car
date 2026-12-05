# Drive test

A rigged car on Rapier's ray-cast vehicle physics, drawn with three.js: the body leans and dips on its springs, each
solid axle tilts over bumps, and springs and dampers move with it.

```
npm install
npm run dev        # http://127.0.0.1:5440
npm test           # physics checks in node, no browser
```

The page loads `public/car/jimny_h35.glb` and its `.json` (another car: `?car=<name>`), made by `kit/rig/rig_car.py` from a car with separate
wheels (see that script's header). `public/car` is a link to the folder your own car files are in. The physics takes its track, axle places and
tyre radius from the car's `.json`. Keys: W A S D or arrows to drive, Space handbrake, X see-through body, C camera,
4 four-wheel drive, R back on its wheels, T back to the start.

- `src/vehicle.js`: the car's physics (no three.js; also runs in node). Numbers for the car are in `JIMNY`.
- `src/world.js`: the test ground: speed humps, staggered bumps, a kerb, a ramp, a side slope.
- `../kit/threejs/rigged-car.js`: moves the axles, springs, dampers and wheels from what the physics reports.
- `test/physics.mjs`, `test/flip.mjs`: rest height, bounce rate, braking, cornering lean, bumps, landing; and that
  steering alone never tips the car.

What is and is not physics: each wheel has its own spring and damper in Rapier; the solid axle is drawn through each
pair of wheels. Body roll in corners is added back (Rapier's vehicle applies about a tenth of it) and fades out past
6 degrees of lean so steering on flat ground cannot roll the car over. Bump stops are added too.
