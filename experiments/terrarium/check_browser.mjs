// The browser build must grow exactly the same world as the native one.
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
const [native = 'target/release/midas-terrarium', wasm = 'target/wasm32-unknown-unknown/web/midas_terrarium_web.wasm'] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(readFileSync(wasm), {});
const w = instance.exports, bits = new DataView(new ArrayBuffer(8));
for (const [seed, years] of [[1, 60], [2, 60], [3, 60]]) {
  w.found(seed, 250);
  const start = performance.now();
  w.live(years * 252);
  const speed = years / (performance.now() - start) * 1000;
  const here = [0, 1, 2, 3].map(k => (bits.setFloat64(0, w.price(k)), bits.getBigUint64(0).toString(16).padStart(16, '0'))).join(' ');
  const there = execFileSync(native, ['digest', '--seed', seed, '--years', years]).toString().trim();
  if (here !== there) throw new Error(`seed ${seed}: browser ${here}, native ${there}`);
  console.log(`seed ${seed}: ${years} years identical to the last bit, ${speed.toFixed(0)} years a second`);
}
