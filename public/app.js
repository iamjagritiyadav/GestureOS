'use strict';
const $=id=>document.getElementById(id);
const runtime=window.GestureRuntime;
let model=null, pixels=null, imageURL=null, generation=0, busy=false, loading=false;
const status=$('model-status');
runtime.names.forEach(name=>{const el=document.createElement('span');el.textContent=name;$('classes').append(el);});
function updateButton(){ $('predict').disabled=!model||!pixels||busy||loading; }
function showStatus(state,message){status.dataset.state=state;$('status-text').textContent=message;$('retry').hidden=!['missing','error'].includes(state);}
function resetResult(){ $('empty').hidden=false;$('result').hidden=true;$('empty-text').textContent=model?'Choose an image and select Analyze gesture.':'The trained model must be installed before predictions can run.'; }
async function init(){
  if(loading||busy)return;
  loading=true;updateButton();showStatus('loading','Checking model availability…');
  try {
    // Detect a missing export before loading/initializing the inference engine.
    const url=new URL('model/model.json',document.baseURI).href;
    const response=await fetch(url,{cache:'no-cache'});
    if(response.status===404){const e=Error('Missing checkpoint');e.code='MISSING';throw e;}
    if(!response.ok)throw Error('Could not retrieve the model manifest.');
    if(!window.tf)throw Error('TensorFlow.js could not load. Check your network and refresh the page.');
    await tf.ready();
    const next=await runtime.load(tf,url);
    if(model)model.dispose();
    model=next;showStatus('ready','Trained model ready · '+tf.getBackend().toUpperCase());
  } catch(error){
    console.error(error);
    if(model){model.dispose();model=null;}
    showStatus(error.code==='MISSING'?'missing':'error',error.code==='MISSING'?'Trained model missing — export the original Keras checkpoint.':error.message);
  } finally {loading=false;resetResult();updateButton();}
}
function clearImage(){
  generation++;pixels=null;
  if(imageURL){URL.revokeObjectURL(imageURL);imageURL=null;}
  $('file').value='';$('preview').removeAttribute('src');$('preview').hidden=true;$('upload-placeholder').hidden=false;
  $('file-row').hidden=true;$('preprocess').hidden=true;$('upload-error').hidden=true;
  resetResult();updateButton();
}
function preprocess(img){
  // Match the training pipeline: luminance grayscale, stretch resize, then divide by 255.
  const canvas=document.createElement('canvas');
  // Oversized images are already outside the original training distribution.
  if(img.naturalWidth*img.naturalHeight>16000000)throw Error('Image dimensions are too large. Resize it before uploading.');
  canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
  const context=canvas.getContext('2d',{willReadFrequently:true});
  context.fillStyle='#000';context.fillRect(0,0,canvas.width,canvas.height);context.drawImage(img,0,0);
  const data=context.getImageData(0,0,canvas.width,canvas.height);
  for(let i=0;i<data.data.length;i+=4){const v=Math.round(0.299*data.data[i]+0.587*data.data[i+1]+0.114*data.data[i+2]);data.data[i]=data.data[i+1]=data.data[i+2]=v;}
  context.putImageData(data,0,0);
  const dest=$('processed').getContext('2d',{willReadFrequently:true});
  dest.imageSmoothingEnabled=true;dest.imageSmoothingQuality='high';
  dest.drawImage(canvas,0,0,128,128);
  const small=dest.getImageData(0,0,128,128).data;
  return Float32Array.from({length:128*128},(_,i)=>small[i*4]/255);
}
async function selectFile(file){
  if(!file)return;
  clearImage();const token=generation;
  try {
    if(!['image/png','image/jpeg','image/webp'].includes(file.type))throw Error('Please choose a PNG, JPEG or WebP image.');
    if(file.size>10*1024*1024)throw Error('Choose an image smaller than 10 MB.');
    const url=URL.createObjectURL(file);imageURL=url;
    const img=new Image();img.src=url;await img.decode();
    if(token!==generation)return;
    pixels=preprocess(img);
    $('preview').src=url;$('preview').hidden=false;$('upload-placeholder').hidden=true;
    $('filename').textContent=file.name;$('file-row').hidden=false;$('preprocess').hidden=false;
    updateButton();
  }catch(error){if(token!==generation)return;clearImage();$('upload-error').textContent=error.message||'Unable to read that image.';$('upload-error').hidden=false;}
}
async function analyze(){
  if(!model||!pixels||busy||loading)return;
  busy=true;const token=generation;updateButton();$('predict').firstChild.textContent='Analyzing… ';
  try {
    const scores=await runtime.predict(tf,model,pixels);
    if(token!==generation)return;
    const ranked=scores.map((p,i)=>({p,name:runtime.names[i]})).sort((a,b)=>b.p-a.p);
    $('gesture').textContent=ranked[0].name;$('confidence').textContent=(ranked[0].p*100).toFixed(2)+'%';$('confidence-fill').style.width=(ranked[0].p*100)+'%';
    $('scores').replaceChildren();
    ranked.forEach(({p,name})=>{
      const row=document.createElement('div');row.className='class-score';
      const heading=document.createElement('div'), label=document.createElement('span'),score=document.createElement('span');label.textContent=name;score.textContent=(p*100).toFixed(2)+'%';heading.append(label,score);
      const track=document.createElement('div'),fill=document.createElement('div');track.className='track';fill.className='fill';fill.style.width=(p*100)+'%';track.append(fill);row.append(heading,track);$('scores').append(row);
    });
    $('empty').hidden=true;$('result').hidden=false;
  }catch(error){console.error(error);if(token===generation){$('upload-error').textContent='Prediction failed: '+error.message;$('upload-error').hidden=false;}}
  finally{busy=false;$('predict').firstChild.textContent='Analyze gesture ';updateButton();}
}
$('dropzone').addEventListener('click',()=>$('file').click());
$('file').addEventListener('change',e=>selectFile(e.target.files[0]));
$('dropzone').addEventListener('dragover',e=>{e.preventDefault();$('dropzone').classList.add('dragover');});
$('dropzone').addEventListener('dragleave',()=>$('dropzone').classList.remove('dragover'));
$('dropzone').addEventListener('drop',e=>{e.preventDefault();$('dropzone').classList.remove('dragover');selectFile(e.dataTransfer.files[0]);});
$('retry').addEventListener('click',init);$('clear').addEventListener('click',clearImage);$('predict').addEventListener('click',analyze);
init();

// The webcam module uses the original CNN only when the real checkpoint is loaded.
window.GestureCNN = {
  getModel: () => model,
  ready: () => !!model && !loading,
  predict: pixels => runtime.predict(tf, model, pixels)
};
