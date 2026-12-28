import { cp, mkdir, rm, copyFile, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const from=(p)=>path.join(root,p), out=from('web-dist');
const model=from('assets/gesture_model.tflite');
const got=createHash('sha256').update(await readFile(model)).digest('hex');
if(got!=='b67472ab8d156ae29ddc23cba6d6171cf68b47c45fed0dbd276f8b6318dfba1a') throw Error('Unexpected classifier hash: '+got);
await rm(out,{recursive:true,force:true});
await cp(from('web'),out,{recursive:true});
for(const d of ['vendor','models'])await mkdir(path.join(out,d),{recursive:true});
async function copy(src,dst){await copyFile(from(src),path.join(out,dst))}
await build({stdin:{contents:"export { loadLiteRt, loadAndCompile, Tensor } from '@litertjs/core';",resolveDir:root,sourcefile:'litert-entry.js'},bundle:true,format:'esm',platform:'browser',outfile:path.join(out,'vendor/litert.mjs')});
await cp(from('node_modules/@litertjs/core/wasm'),path.join(out,'vendor/litert-wasm'),{recursive:true});
await copy('node_modules/@mediapipe/tasks-vision/vision_bundle.mjs','vendor/vision_bundle.mjs');
await cp(from('node_modules/@mediapipe/tasks-vision/wasm'),path.join(out,'vendor/vision-wasm'),{recursive:true});
const batch=JSON.parse(await readFile(from('scripts/web-batch-offsets.json'),'utf8'));
const browserModel=Buffer.from(await readFile(model));
if(got!==batch.source_sha256)throw Error('Model metadata patch does not match source');
for(const offset of batch.offsets){if(browserModel.readInt32LE(offset)!==-1)throw Error('Unexpected dynamic dimension');browserModel.writeInt32LE(1,offset);}
const fixedHash=createHash('sha256').update(browserModel).digest('hex');
if(fixedHash!==batch.fixed_sha256)throw Error('Browser model hash mismatch');
await writeFile(path.join(out,'models/gesture_model.tflite'),browserModel);
for(const n of ['hand_landmarker.task','class_names.json','model_config.json']) await copy('assets/'+n,'models/'+n);
await copy('research/deployment_metrics.json','models/deployment_metrics.json');
await writeFile(path.join(out,'model-sha256.txt'),got+'  original desktop export\n'+fixedHash+'  gesture_model.tflite (fixed batch metadata)\n');
console.log('Static GestureOS browser build ready at web-dist. Classifier SHA256:',got);
