// The test ground: flat tarmac with things that work the suspension. Each piece is added to the physics world and,
// when a three.js scene is given, drawn too. No scene = physics only (node tests).
import { RAPIER } from './vehicle.js';

// name, kind, numbers. Places are metres; the car starts at the origin facing +Z.
export const COURSE = [
  // speed humps across the lane: both wheels of an axle rise together
  { name: 'hump 1', kind: 'hump', x: 0, z: 14, width: 5, height: 0.09, radius: 1.2 },
  { name: 'hump 2', kind: 'hump', x: 0, z: 19, width: 5, height: 0.09, radius: 1.2 },
  { name: 'hump 3', kind: 'hump', x: 0, z: 24, width: 5, height: 0.12, radius: 1.2 },
  // staggered bumps: left wheel up while the right is down, then the other way (the axles tilt)
  ...Array.from({ length: 8 }, (_, i) => ({ name: `stagger ${i + 1}`, kind: 'hump', x: i % 2 ? -0.71 : 0.71, z: 36 + i * 1.6, width: 1.0, height: 0.15, radius: 0.9 })),
  // kerb-height blocks under one side only
  { name: 'kerb left', kind: 'box', x: 0.9, z: 58, hx: 0.6, hy: 0.06, hz: 3, tilt: 0 },
  // a ramp to leave the ground
  { name: 'ramp', kind: 'box', x: -9, z: 30, hx: 2.2, hy: 0.5, hz: 3, tilt: -0.12, y: -0.15 },
  // a side slope to drive across
  { name: 'side slope', kind: 'box', x: 12, z: 30, hx: 5, hy: 0.5, hz: 14, roll: 0.26, y: 0.2 },
];

export function buildWorld(world, THREE = null, scene = null) {
  const out = { meshes: [] };
  world.createCollider(RAPIER.ColliderDesc.cuboid(20000, 0.5, 20000).setTranslation(0, -0.5, 0).setFriction(1));
  const mat = THREE && new THREE.MeshStandardMaterial({ color: 0xd9a441, roughness: 0.8 });
  const mat2 = THREE && new THREE.MeshStandardMaterial({ color: 0x8c949c, roughness: 0.9 });
  for (const c of COURSE) {
    if (c.kind === 'hump') {
      // a cylinder lying across the lane, sunk so only `height` of it stands above the ground
      const q = { x: 0, y: 0, z: Math.SQRT1_2, w: Math.SQRT1_2 };      // cylinder's own axis (Y) laid along X
      world.createCollider(RAPIER.ColliderDesc.cylinder(c.width / 2, c.radius).setTranslation(c.x, c.height - c.radius, c.z).setRotation(q).setFriction(1));
      if (scene) {
        const m = new THREE.Mesh(new THREE.CylinderGeometry(c.radius, c.radius, c.width, 64, 1), mat);
        m.position.set(c.x, c.height - c.radius, c.z); m.quaternion.set(q.x, q.y, q.z, q.w); m.receiveShadow = true; scene.add(m); out.meshes.push(m);
      }
    } else if (c.kind === 'box') {
      const q = quat(c.tilt || 0, c.roll || 0);
      const y = (c.y ?? 0) + (c.tilt || c.roll ? 0 : c.hy);
      world.createCollider(RAPIER.ColliderDesc.cuboid(c.hx, c.hy, c.hz).setTranslation(c.x, y, c.z).setRotation(q).setFriction(1));
      if (scene) {
        const m = new THREE.Mesh(new THREE.BoxGeometry(c.hx * 2, c.hy * 2, c.hz * 2), mat2);
        m.position.set(c.x, y, c.z); m.quaternion.set(q.x, q.y, q.z, q.w); m.receiveShadow = true; m.castShadow = true; scene.add(m); out.meshes.push(m);
      }
    }
  }
  return out;
}

// turn about X (tilt, nose-up ramp) then about Z (roll, side slope)
function quat(tilt, roll) {
  const cx = Math.cos(tilt / 2), sx = Math.sin(tilt / 2), cz = Math.cos(roll / 2), sz = Math.sin(roll / 2);
  return { x: sx * cz, y: sx * sz, z: cx * sz, w: cx * cz };
}
