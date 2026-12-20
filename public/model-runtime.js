// Original src/model.py architecture, with checkpoint weights assigned in layer order.
(function (root) {
  'use strict';
  const labels = ['01_palm','02_l','03_fist','04_fist_moved','05_thumb','06_index','07_ok','08_palm_moved','09_c','10_down'];
  const names = ['Palm','L','Fist','Fist moved','Thumb','Index','OK','Palm moved','C','Down'];
  const shapes = [[3,3,1,32],[32],[3,3,32,64],[64],[3,3,64,128],[128],[32768,128],[128],[128,10],[10]];
  function build(tf) {
    const model = tf.sequential();
    model.add(tf.layers.conv2d({inputShape:[128,128,1],filters:32,kernelSize:3,activation:'relu',padding:'same'}));
    model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
    model.add(tf.layers.conv2d({filters:64,kernelSize:3,activation:'relu',padding:'same'}));
    model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
    model.add(tf.layers.conv2d({filters:128,kernelSize:3,activation:'relu',padding:'same'}));
    model.add(tf.layers.maxPooling2d({poolSize:2,strides:2}));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({units:128,activation:'relu'}));
    model.add(tf.layers.dropout({rate:0.5}));
    model.add(tf.layers.dense({units:10,activation:'softmax'}));
    return model;
  }
  function validate(meta) {
    if (meta.format !== 'gesture-cnn-weights-v1' || JSON.stringify(meta.labels) !== JSON.stringify(labels)) throw Error('Model format or class ordering is incorrect.');
    if (!Array.isArray(meta.weightsManifest) || meta.weightsManifest.length !== 1) throw Error('Model manifest is invalid.');
    const group = meta.weightsManifest[0];
    if (!Array.isArray(group.weights) || group.weights.length !== shapes.length || !Array.isArray(group.paths) || !group.paths.length || group.paths.some(p => !/^weights-\d{3}-[a-f0-9]{12}\.bin$/.test(p))) throw Error('Weight manifest is invalid.');
    group.weights.forEach((w,i) => {
      if (w.name !== 'weight_'+i || w.dtype !== 'float32' || JSON.stringify(w.shape) !== JSON.stringify(shapes[i])) throw Error('Unexpected weight shape or type.');
    });
    if (!Array.isArray(meta.parity) || meta.parity.length !== 10 || meta.parity.some(x=>!Number.isFinite(x)||x<0||x>1)) throw Error('Reference probabilities are missing.');
    return group;
  }
  async function load(tf, url, fetcher = fetch) {
    const response = await fetcher(url,{cache:'no-cache'});
    if(response.status === 404) { const e = Error('Trained model not installed.'); e.code='MISSING'; throw e; }
    if(!response.ok) throw Error('Model manifest request failed ('+response.status+').');
    const meta=await response.json(), group=validate(meta);
    const base = new URL('.',url);
    const shards = await Promise.all(group.paths.map(async path => {
      const response = await fetcher(new URL(path,base).href);
      if(!response.ok) throw Error('Missing model shard: '+path);
      return new Uint8Array(await response.arrayBuffer());
    }));
    const bytes = shards.reduce((n,a)=>n+a.length,0);
    const expected = shapes.reduce((n,s)=>n+4*s.reduce((a,b)=>a*b,1),0);
    if(bytes!==expected) throw Error('Model weight files are incomplete.');
    const combined = new Uint8Array(bytes);
    let offset=0;
    for(const shard of shards){combined.set(shard,offset);offset+=shard.length;}
    const tensors = tf.io.decodeWeights(combined.buffer,group.weights);
    const model = build(tf);
    try {
      model.setWeights(group.weights.map(w=>tensors[w.name]));
      const reference = Float32Array.from({length:128*128},(_,i)=>((i*37+11)%256)/255);
      const scores = await predict(tf, model, reference);
      if (scores.some((v,i)=>Math.abs(v-meta.parity[i])>0.003)) throw Error('Exported model failed the Keras-to-browser consistency check.');
      return model;
    } catch(error) {
      model.dispose(); throw error;
    } finally {Object.values(tensors).forEach(t=>t.dispose());}
  }
  async function predict(tf,model,pixels) {
    if(pixels.length !== 128*128) throw Error('Invalid model input size.');
    const output = tf.tidy(()=>model.predict(tf.tensor4d(pixels,[1,128,128,1])));
    try {
      const values=Array.from(await output.data());
      if(values.length!==10 || values.some(v=>!Number.isFinite(v)||v<0||v>1) || Math.abs(values.reduce((a,b)=>a+b,0)-1)>0.01) throw Error('Invalid prediction probabilities.');
      return values;
    } finally {output.dispose();}
  }
  root.GestureRuntime = {labels,names,shapes,build,validate,load,predict};
  if(typeof module!=='undefined') module.exports=root.GestureRuntime;
})(typeof window!=='undefined'?window:globalThis);
