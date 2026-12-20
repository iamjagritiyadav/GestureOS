const { test } = require('node:test');
const assert = require('node:assert/strict');
const runtime = require('../public/model-runtime.js');
const manifest = () => ({
  format:'gesture-cnn-weights-v1',labels:[...runtime.labels],
  parity:Array(10).fill(0.1),
  weightsManifest:[{paths:['weights-000-123456abcdef.bin'],weights:runtime.shapes.map((shape,i)=>({name:'weight_'+i,dtype:'float32',shape:[...shape]}))}]
});
test('original label order and valid manifest',()=>{
  assert.deepEqual(runtime.labels,['01_palm','02_l','03_fist','04_fist_moved','05_thumb','06_index','07_ok','08_palm_moved','09_c','10_down']);
  assert.equal(runtime.validate(manifest()).weights.length,10);
});
test('CNN parameter count matches original README',()=>{
  assert.equal(runtime.shapes.reduce((n,s)=>n+s.reduce((a,b)=>a*b,1),0),4288394);
});
test('reject reordered labels, invalid shape, unsafe shard paths',()=>{
  const a=manifest();a.labels.reverse();assert.throws(()=>runtime.validate(a));
  const b=manifest();b.weightsManifest[0].weights[0].shape=[1];assert.throws(()=>runtime.validate(b));
  const c=manifest();c.weightsManifest[0].paths=['../weights.bin'];assert.throws(()=>runtime.validate(c));
});
test('missing model is explicitly reported',async()=>{
  await assert.rejects(runtime.load({},'https://example.com/model/model.json',async()=>({status:404})),{code:'MISSING'});
});
test('missing shard is explicitly reported',async()=>{
  await assert.rejects(runtime.load({},'https://example.com/model/model.json',async url=>url.endsWith('.json')?{ok:true,json:async()=>manifest()}:{ok:false}),/Missing model shard/);
});
