import {FilesetResolver, HandLandmarker} from './vendor/vision_bundle.mjs';
import {loadLiteRt, loadAndCompile, Tensor} from './vendor/litert.mjs';
const $ = id=>document.getElementById(id);
const labels=['dislike','fist','like','no_gesture','one','palm','stop','two_up'];
const title=s=>s.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());
const preview=$('preview'), ctx=preview.getContext('2d');
const frame=document.createElement('canvas'), fc=frame.getContext('2d',{willReadFrequently:true});
let model,tracker,loaded=null,stream=null,mode=null,run=0,frameTime=-1,lastTick=0,avgFPS=0;
let active='DISARMED',candidate=null,since=0,fired=false,lastCommand=0,lastHand=0,neutralAt=0,latched=false,pinch=false,pinchAt=0,lastPointer=null,scrollY=null,stopAt=0;
const scoreRows={};
for(const name of labels){
  const r=document.createElement('div');r.className='score-row';
  const tag=document.createElement('span');tag.textContent=title(name);
  const t=document.createElement('div');t.className='track';const fill=document.createElement('div');fill.className='fill';t.append(fill);
  const val=document.createElement('span');val.className='score-val';val.textContent='—';
  r.append(tag,t,val);$('scores').append(r);scoreRows[name]={fill,val};
}
function status(text,kind=''){const s=$('runtimeStatus');s.textContent=text;s.className='status '+kind;}
function resetScores(label='—'){ $('gesture').textContent=label;$('confidence').textContent='—';for(const {fill,val} of Object.values(scoreRows)){fill.style.width='0%';val.textContent='—';} }
function showScores(scores){let i=scores.indexOf(Math.max(...scores));$('gesture').textContent=title(labels[i]);$('confidence').textContent=(100*scores[i]).toFixed(1)+'%';labels.forEach((l,j)=>{scoreRows[l].fill.style.width=100*scores[j]+'%';scoreRows[l].val.textContent=(100*scores[j]).toFixed(1)+'%'});return {label:labels[i],confidence:scores[i]};}
function state(next,msg){active=next;$('controlState').textContent=next;$('controlState').style.color=next==='ACTIVE'?'#72e5cc':'#f4c57e';$('actionHint').textContent=msg;candidate=null;since=0;fired=false;latched=false;neutralAt=0;pinch=false;lastPointer=null;scrollY=null;stopAt=0;$('virtualCursor').classList.add('hidden');$('arm').disabled=!stream||next!=='DISARMED';}
function disarm(msg='Stopped. Arm again to activate.'){state('DISARMED',msg);}
async function predict(data){
 const input=new Tensor(data,[1,224,224,3]);let outputs;
 try{
  outputs=await model.run([input]);
  const scores=Array.from(await outputs[0].data());
  if(scores.length!==8||scores.some(x=>!Number.isFinite(x)||x<0)||Math.abs(scores.reduce((a,b)=>a+b,0)-1)>.02)throw new Error('Unexpected classifier output');
  return scores;
 }finally{input.delete();if(outputs)for(const output of outputs)output.delete();}
}
async function init(){
  if(model&&tracker)return;if(loaded)return loaded;
  status('Loading AI models…');$('start').disabled=true;$('file').disabled=true;
  loaded=(async()=>{
    
    const config=await (await fetch('./models/model_config.json')).json();
    if(JSON.stringify(config.class_names)!==JSON.stringify(labels)||JSON.stringify(config.input_size)!=='[224,224,3]'||JSON.stringify(config.pixel_range)!=='[0,255]'||!config.built_in_preprocessing)throw Error('Classifier configuration mismatch.');
    await loadLiteRt(new URL('./vendor/litert-wasm/',location.href).href);
    model=await loadAndCompile(new URL('./models/gesture_model.tflite',location.href).href,{accelerator:'wasm'});
    await predict(new Float32Array(224*224*3));
    const fileset=await FilesetResolver.forVisionTasks(new URL('./vendor/vision-wasm/',location.href).href);
    tracker=await HandLandmarker.createFromOptions(fileset,{baseOptions:{modelAssetPath:new URL('./models/hand_landmarker.task',location.href).href,delegate:'CPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5,minTrackingConfidence:.5});
    status('Model & tracker ready','ready');$('message').textContent='Ready. Camera frames stay in your browser.';
  })();
  try{await loaded;}catch(e){model=null;tracker=null;loaded=null;status('Model load failed','error');$('message').textContent=e.message;throw e;}finally{$('start').disabled=!!stream;$('file').disabled=false;}
}
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
function bounds(p){const xs=p.map(q=>q.x),ys=p.map(q=>q.y),x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y;if(w<.015||h<.015||![x,y,w,h].every(Number.isFinite))return null;return [clamp(y-.15*h),clamp(x-.15*w),clamp(y+1.15*h),clamp(x+1.15*w)];}
async function classify(b){
 const w=frame.width,h=frame.height,pixels=fc.getImageData(0,0,w,h).data;
 const out=new Float32Array(224*224*3);
 let at=0;
 for(let j=0;j<224;j++){
  const y=(b[0]+(b[2]-b[0])*j/223)*(h-1),y0=Math.floor(y),y1=Math.min(h-1,y0+1),dy=y-y0;
  for(let i=0;i<224;i++){
   const x=(b[1]+(b[3]-b[1])*i/223)*(w-1),x0=Math.floor(x),x1=Math.min(w-1,x0+1),dx=x-x0;
   const a=(y0*w+x0)*4,z=(y0*w+x1)*4,c=(y1*w+x0)*4,d=(y1*w+x1)*4;
   for(let k=0;k<3;k++)out[at++]=(pixels[a+k]*(1-dx)+pixels[z+k]*dx)*(1-dy)+(pixels[c+k]*(1-dx)+pixels[d+k]*dx)*dy;
  }
 }
 return predict(out);
}
const links=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function draw(source,hands,b,mirror){
 const w=frame.width,h=frame.height;preview.width=w;preview.height=h;ctx.save();if(mirror){ctx.translate(w,0);ctx.scale(-1,1);}ctx.drawImage(source,0,0,w,h);ctx.strokeStyle='#72e5cc';ctx.fillStyle='#d3fff4';ctx.lineWidth=Math.max(1.5,w/320);
 for(const p of hands){for(const [a,z] of links){ctx.beginPath();ctx.moveTo(p[a].x*w,p[a].y*h);ctx.lineTo(p[z].x*w,p[z].y*h);ctx.stroke();}for(const q of p){ctx.beginPath();ctx.arc(q.x*w,q.y*h,Math.max(2,w/260),0,Math.PI*2);ctx.fill();}}
 if(b)ctx.strokeRect(b[1]*w,b[0]*h,(b[3]-b[1])*w,(b[2]-b[0])*h);ctx.restore();
 $('cameraEmpty').classList.add('hidden');
}
async function sample(source,mirror,now){
 const token=run;
 const w=source.videoWidth||source.naturalWidth||source.width,h=source.videoHeight||source.naturalHeight||source.height;const scale=Math.min(1,640/w);frame.width=Math.round(w*scale);frame.height=Math.round(h*scale);fc.drawImage(source,0,0,frame.width,frame.height);
 const result=mode==='IMAGE'?tracker.detect(frame):tracker.detectForVideo(frame,now);
 const hands=result.landmarks||[],b=hands.length===1?bounds(hands[0]):null;
 draw(frame,hands,b,mirror);
 if(!b){resetScores(hands.length>1?'Multiple hands':'No hand');if(hands.length>1&&active!=='DISARMED')disarm('Multiple hands detected. Re-arm.');else if(active!=='DISARMED'&&now-lastHand>750)disarm('Hand tracking lost. Re-arm.');return;}
 lastHand=now;const scores=await classify(b);if(token!==run)return;const prediction=showScores(scores);
 if(stream)control(prediction,hands[0],now);
}
async function step(token){
 if(token!==run||!stream)return;
 if ($('video').readyState>=2&&$('video').currentTime!==frameTime){
   try{const now=performance.now();if(lastTick){const current=1000/(now-lastTick);avgFPS=avgFPS?avgFPS*.8+current*.2:current;}$('fps').textContent=(avgFPS||0).toFixed(1)+' FPS';lastTick=now;frameTime=$('video').currentTime;await sample($('video'),true,now);if(token!==run)return;$('arm').disabled=active!=='DISARMED'||performance.now()-lastHand>750;}catch(e){stopCamera();status('Inference error','error');$('message').textContent=e.message;return;}
 }
 requestAnimationFrame(()=>step(token));
}
async function startCamera(){
 if(stream)return;const token=++run;$('message').textContent='Loading local inference…';
 try{await init();if(token!==run)return;await tracker.setOptions({runningMode:'VIDEO'});mode='VIDEO';const s=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false});if(token!==run){s.getTracks().forEach(t=>t.stop());return;}stream=s;$('video').srcObject=s;await $('video').play();s.getVideoTracks().forEach(t=>t.addEventListener('ended',()=>stopCamera(),{once:true}));frameTime=-1;lastTick=0;avgFPS=0;$('start').disabled=true;$('stop').disabled=false;$('cameraState').textContent='LIVE';$('cameraState').className='tag ready';$('message').textContent='Show one hand in good light.';disarm('Preview only. Arm the sandbox to try interaction.');step(token);
 }catch(e){stopCamera();$('message').textContent=e.message||'Camera access failed.';}
}
function stopCamera(){
 ++run;const old=stream;stream=null;if(old)old.getTracks().forEach(t=>t.stop());$('video').srcObject=null;$('stop').disabled=true;$('start').disabled=false;$('arm').disabled=true;$('cameraState').textContent='OFF';$('cameraState').className='tag';$('fps').textContent='— FPS';resetScores();ctx.clearRect(0,0,preview.width,preview.height);$('cameraEmpty').classList.remove('hidden');disarm('Camera stopped. Sandbox disarmed.');
}
async function upload(file){
 if(!file)return;stopCamera();const token=++run;let objectURL;
 try{await init();if(token!==run)return;await tracker.setOptions({runningMode:'IMAGE'});mode='IMAGE';objectURL=URL.createObjectURL(file);const img=new Image();img.src=objectURL;await img.decode();if(token!==run)return;await sample(img,false,performance.now());if(token!==run)return;$('cameraState').textContent='PHOTO';$('message').textContent='Photo processed locally. Upload another image or start the camera.';
 }catch(e){$('message').textContent=e.message;}finally{if(objectURL)URL.revokeObjectURL(objectURL);$('file').value='';}
}
const norm=(a,b,aspect)=>Math.hypot((a.x-b.x)*aspect,a.y-b.y);
function stable(l,now,hold=400){if(l!==candidate){candidate=l;since=now;fired=false;}if(!l||fired||now-since<hold)return false;fired=true;return true;}
function control(o,p,now){
 if(active==='DISARMED')return;
 const l=o.confidence>=.90?o.label:null;
 if(o.confidence>=.85&&['fist','stop'].includes(o.label)){stopAt=stopAt||now;if(now-stopAt>=300){disarm('Stopped by '+o.label+'. Re-arm to continue.');return;}}else stopAt=0;
 if(active==='READY'){if(stable(l==='palm'?'palm':null,now,500))state('ACTIVE','Sandbox active. Use the gesture for your selected mode.');return;}
 const profile=$('profile').value,aspect=frame.width/frame.height;
 if(profile==='cursor'){
   // Geometry is used only inside the armed sandbox, not Windows.
   const extended=norm(p[8],p[0],aspect)>1.12*norm(p[6],p[0],aspect);
   const gap=norm(p[4],p[8],aspect)/Math.max(.04,norm(p[0],p[9],aspect));
   if(extended||pinch||(lastPointer&&gap<.20)){
      const next=[clamp((1-p[8].x-.12)/.76,.03,.97),clamp((p[8].y-.12)/.76,.03,.97)];
      lastPointer=lastPointer?lastPointer.map((v,i)=>v+.5*(next[i]-v)):next;
      const c=$('virtualCursor');c.classList.remove('hidden');c.style.left=100*lastPointer[0]+'%';c.style.top=100*lastPointer[1]+'%';
      if(!pinch&&gap<.20){pinch=true;pinchAt=now;}
      if(pinch&&gap>.34){if(now-pinchAt>=100&&now-lastCommand>500){const r=$('sandbox').getBoundingClientRect(),x=r.left+lastPointer[0]*r.width,y=r.top+lastPointer[1]*r.height;const target=document.elementFromPoint(x,y)?.closest('.target');if(target){target.click();lastCommand=now;}}pinch=false;}
   }else{$('virtualCursor').classList.add('hidden');lastPointer=null;}
 }else if(profile==='scroll'){
   if(l==='two_up'){const y=(p[8].y+p[12].y)/2;if(scrollY!==null){const delta=scrollY-y;if(Math.abs(delta)>.012){$('scrollBox').scrollBy(0,-delta*900);scrollY=y;}}else scrollY=y;}else scrollY=null;
 }else if(profile==='slides'){
   if(!l||l==='no_gesture'){neutralAt=neutralAt||now;if(now-neutralAt>250)latched=false;}else neutralAt=0;
   if(stable(l,now,450)&&!latched&&now-lastCommand>800&&['like','dislike'].includes(l)){changeSlide(l==='like'?1:-1);latched=true;lastCommand=now;}
 }
}
const slides=[['GestureOS','Touchless interaction for everyday tasks.'],['On-device AI','Hand landmarks + MobileNetV3Small classifier.'],['Practical use','Presentations, reading, and accessible interaction prototypes.']];let slide=0;
function changeSlide(delta){slide=clamp(slide+delta,0,slides.length-1);$('slideNum').textContent=String(slide+1).padStart(2,'0')+' / 03';$('slideTitle').textContent=slides[slide][0];$('slideText').textContent=slides[slide][1];}
$('start').addEventListener('click',startCamera);$('stop').addEventListener('click',stopCamera);$('file').addEventListener('change',e=>upload(e.target.files[0]));$('pause').addEventListener('click',()=>disarm('Emergency stop. Re-arm to continue.'));
$('arm').addEventListener('click',()=>{if(stream&&performance.now()-lastHand<750)state('READY','Hold an open palm for half a second to activate.');});
$('profile').addEventListener('change',e=>{const value=e.target.value;for(const [key,id] of [['cursor','cursorView'],['scroll','scrollView'],['slides','slidesView']])$(id).classList.toggle('hidden',value!==key);disarm('Profile changed. Re-arm to continue.');});
$('prevSlide').addEventListener('click',()=>changeSlide(-1));$('nextSlide').addEventListener('click',()=>changeSlide(1));
document.querySelectorAll('.target').forEach(b=>b.addEventListener('click',()=>{document.querySelectorAll('.target').forEach(x=>x.classList.remove('selected'));b.classList.add('selected');$('actionHint').textContent='Selected tile '+b.dataset.target+'.'}));
window.addEventListener('keydown',e=>{if(e.key==='Escape')disarm('Escape pressed. Re-arm to continue.');});document.addEventListener('visibilitychange',()=>{if(document.hidden&&stream)stopCamera();});window.addEventListener('pagehide',()=>{if(stream)stopCamera();});
// Leave camera access entirely user-initiated. Load weights so visitors know readiness.
init().catch(e=>console.error(e));
