// Live inference. The pretrained MediaPipe demo is separate from the original CNN.
const $ = id => document.getElementById(id);
const VIDEO = $('webcam');
const CANVAS = $('landmarks');
const DEMO_CLASSES = {
  Closed_Fist:'Closed fist', Open_Palm:'Open palm', Pointing_Up:'Pointing up',
  Thumb_Down:'Thumb down', Thumb_Up:'Thumb up', Victory:'Victory', ILoveYou:'I love you'
};
const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let recognizer=null, preparing=null, stream=null, active=false, generation=0, raf=0, lastFrame=-1, lastTick=0, lastTimestamp=-1;
const crop=document.createElement('canvas');crop.width=crop.height=128;
function uiResult(label, score=null) {
  const text=Number.isFinite(score)?(score*100).toFixed(1)+'%':'—';
  $('live-gesture').textContent=label;$('overlay-gesture').textContent=label;
  $('live-confidence').textContent=text;$('overlay-score').textContent=score===null?'':text;
  $('live-fill').style.width=Number.isFinite(score)?Math.max(0,Math.min(1,score))*100+'%':'0%';
}
function error(message){$('camera-error').textContent=message;$('camera-error').hidden=false;}
function setEngine(){
  const cnn=$('engine').value==='cnn';
  $('engine-note').textContent=cnn?'Original 10-class CNN. Requires your exported checkpoint; webcam accuracy may differ from infrared training images.':'Pretrained MediaPipe demo (seven gestures); not the original CNN or its reported accuracy.';
  $('live-classes').replaceChildren();
  for(const name of cnn?window.GestureRuntime.names:Object.values(DEMO_CLASSES)){
    const item=document.createElement('span');item.textContent=name;$('live-classes').append(item);
  }
  uiResult(active?'Show your hand':'Waiting for camera');
  if(cnn&&!window.GestureCNN?.ready())error('Original CNN weights are missing or still loading. Export them, or select the pretrained MediaPipe demo.');
  else $('camera-error').hidden=true;
}
async function getRecognizer(){
  if(recognizer)return recognizer;
  if(!preparing)preparing=(async()=>{
    const { FilesetResolver, GestureRecognizer }=await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs');
    const files=await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm');
    return GestureRecognizer.createFromOptions(files,{
      baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task',delegate:'CPU'},
      runningMode:'VIDEO',numHands:1,minHandDetectionConfidence:0.5
    });
  })();
  try {recognizer=await preparing;return recognizer;}finally{preparing=null;}
}
function draw(points){
  if(CANVAS.width!==VIDEO.videoWidth||CANVAS.height!==VIDEO.videoHeight){CANVAS.width=VIDEO.videoWidth;CANVAS.height=VIDEO.videoHeight;}
  const ctx=CANVAS.getContext('2d');ctx.clearRect(0,0,CANVAS.width,CANVAS.height);
  if(!points?.length)return;
  const w=CANVAS.width,h=CANVAS.height;
  ctx.strokeStyle='#59e9c4';ctx.lineWidth=Math.max(2,w/220);ctx.lineCap='round';
  for(const [a,b] of CONNECTIONS){if(!points[a]||!points[b])continue;ctx.beginPath();ctx.moveTo(points[a].x*w,points[a].y*h);ctx.lineTo(points[b].x*w,points[b].y*h);ctx.stroke();}
  ctx.fillStyle='#f9ffff';for(const p of points){ctx.beginPath();ctx.arc(p.x*w,p.y*h,Math.max(2,w/160),0,Math.PI*2);ctx.fill();}
}
function cnnInput(points){
  const w=VIDEO.videoWidth,h=VIDEO.videoHeight, xs=points.map(p=>p.x*w), ys=points.map(p=>p.y*h);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const size=Math.min(Math.max((maxX-minX)*1.5,(maxY-minY)*1.5,20),Math.min(w,h));
  const x=Math.max(0,Math.min(w-size,(minX+maxX-size)/2)),y=Math.max(0,Math.min(h-size,(minY+maxY-size)/2));
  const ctx=crop.getContext('2d',{willReadFrequently:true});ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
  ctx.drawImage(VIDEO,x,y,size,size,0,0,128,128);
  const rgba=ctx.getImageData(0,0,128,128).data;
  return Float32Array.from({length:128*128},(_,i)=>Math.round(.299*rgba[i*4]+.587*rgba[i*4+1]+.114*rgba[i*4+2])/255);
}
function stop(reset=true){
  generation++;active=false;cancelAnimationFrame(raf);
  if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}
  VIDEO.pause();VIDEO.srcObject=null;VIDEO.hidden=true;CANVAS.hidden=true;$('live-overlay').hidden=true;
  $('camera-placeholder').hidden=false;$('start-camera').disabled=false;$('start-camera').textContent='Start camera';
  $('stop-camera').disabled=true;$('camera-badge').textContent='Camera off';$('fps').textContent='Standby';
  if(reset)uiResult('Waiting for camera');
}
async function loop(token){
  if(!active||token!==generation)return;
  const now=performance.now();
  if(VIDEO.readyState>=2&&VIDEO.currentTime!==lastFrame&&now-lastTick>=100){
    const delta=now-lastTick;lastTick=now;lastFrame=VIDEO.currentTime;
    const mode=$('engine').value;
    try{
      lastTimestamp=Math.max(now,lastTimestamp+0.01);
      const result=recognizer.recognizeForVideo(VIDEO,lastTimestamp);
      const points=result.landmarks?.[0];
      draw(points);
      if(!points?.length){uiResult('No hand detected');}
      else if(mode==='cnn'){
        if(!window.GestureCNN?.ready()){uiResult('CNN weights unavailable');}
        else{
          const scores=await window.GestureCNN.predict(cnnInput(points));
          if(!active||token!==generation)return;
          if($('engine').value===mode){
            const max=Math.max(...scores), i=scores.indexOf(max);
            uiResult(window.GestureRuntime.names[i],max);
          }
        }
      } else{
        const top=result.gestures?.[0]?.[0];
        if(!top||!DEMO_CLASSES[top.categoryName]||top.score<0.5)uiResult('Gesture not recognized');
        else uiResult(DEMO_CLASSES[top.categoryName],top.score);
      }
      $('fps').textContent=(delta>0?Math.round(1000/delta):0)+' predictions/s';
    }catch(e){if(token===generation){stop(false);uiResult('Recognition stopped');error('Recognition error: '+(e.message||e));}return;}
  }
  if(active&&token===generation)raf=requestAnimationFrame(()=>loop(token));
}
async function start(){
  if(active||$('start-camera').disabled)return;
  if(!navigator.mediaDevices?.getUserMedia){error('Camera access requires HTTPS or localhost in a supported browser.');return;}
  const token=++generation;
  $('camera-error').hidden=true;$('start-camera').disabled=true;$('start-camera').textContent='Starting…';$('stop-camera').disabled=false;
  $('camera-badge').textContent='Requesting camera';
  try{
    const acquired=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:480}},audio:false});
    if(token!==generation){acquired.getTracks().forEach(t=>t.stop());return;}
    stream=acquired;VIDEO.srcObject=stream;await VIDEO.play();
    if(token!==generation)return;
    $('camera-placeholder').hidden=true;VIDEO.hidden=false;CANVAS.hidden=false;$('live-overlay').hidden=false;
    $('camera-badge').textContent='Loading model';uiResult('Loading recognition model');
    await getRecognizer();
    if(token!==generation)return;
    for(const track of stream.getVideoTracks())track.addEventListener('ended',()=>{if(token===generation){stop();error('Camera disconnected. Start it again.');}},{once:true});
    active=true;lastFrame=-1;lastTick=performance.now()-100;
    $('camera-badge').textContent='Camera live';$('start-camera').textContent='Camera running';setEngine();raf=requestAnimationFrame(()=>loop(token));
  }catch(e){
    if(token!==generation)return;
    stop();error(e.name==='NotAllowedError'?'Camera permission denied. Allow access in your browser and try again.':e.name==='NotFoundError'?'No camera detected. Connect a webcam and try again.':'Could not start recognition: '+(e.message||e));
  }
}
$('start-camera').addEventListener('click',start);$('stop-camera').addEventListener('click',()=>stop());
$('engine').addEventListener('change',setEngine);
$('live-tab').addEventListener('click',()=>{$('live-workspace').hidden=false;$('upload-workspace').hidden=true;$('live-tab').setAttribute('aria-pressed','true');$('upload-tab').setAttribute('aria-pressed','false');});
$('upload-tab').addEventListener('click',()=>{stop();$('live-workspace').hidden=true;$('upload-workspace').hidden=false;$('live-tab').setAttribute('aria-pressed','false');$('upload-tab').setAttribute('aria-pressed','true');});
window.addEventListener('pagehide',()=>stop());
setEngine();
