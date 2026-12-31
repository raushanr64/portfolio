const still=matchMedia('(prefers-reduced-motion:reduce)').matches;
if('IntersectionObserver' in window){document.documentElement.classList.add('js');const o=new IntersectionObserver(l=>l.forEach(x=>x.isIntersecting&&x.target.classList.add('on')),{threshold:.1});document.querySelectorAll('.rv').forEach(x=>o.observe(x))}
const R=['I build AI chatbots','I teach agents to play games','I make computers recognise faces','I classify support tickets'],t=document.getElementById('ty');
if(!still){let i=0,n=0,d=1;(function type(){n+=d;t.textContent=R[i].slice(0,n);let w=d>0?65:30;if(n===R[i].length){d=-1;w=1500}else if(n===0){d=1;i=(i+1)%R.length}setTimeout(type,w)})()}
const c=document.querySelector('canvas'),x=c.getContext('2d');let W,H,P,m={x:-999,y:-999};
function size(){W=c.width=c.offsetWidth;H=c.height=c.offsetHeight;P=Array.from({length:Math.min(90,W/14|0)},()=>({x:Math.random()*W,y:Math.random()*H,u:Math.random()-.5,v:Math.random()-.5}));if(still)draw()}
function line(p,q,max,col){const d=Math.hypot(p.x-q.x,p.y-q.y);if(d<max){x.strokeStyle=col+(1-d/max)*.45+')';x.beginPath();x.moveTo(p.x,p.y);x.lineTo(q.x,q.y);x.stroke()}}
function draw(){x.clearRect(0,0,W,H);P.forEach((p,i)=>{p.x+=p.u;p.y+=p.v;if(p.x<0||p.x>W)p.u*=-1;if(p.y<0||p.y>H)p.v*=-1;x.fillStyle='#ffd83399';x.beginPath();x.arc(p.x,p.y,2,0,7);x.fill();for(let j=i+1;j<P.length;j++)line(p,P[j],120,'rgba(140,150,255,');line(p,m,180,'rgba(255,216,51,')});if(!still)requestAnimationFrame(draw)}
c.parentElement.addEventListener('pointermove',e=>{const r=c.getBoundingClientRect();m={x:e.clientX-r.left,y:e.clientY-r.top}});
addEventListener('resize',size);size();if(!still)draw();

// ---- ML lab: 2-8-8-1 MLP with backprop ----
(()=>{
const $=id=>document.getElementById(id),cv=$('nn'),g=cv.getContext('2d'),lc=$('lc').getContext('2d'),S=360,L=[2,8,8,1];
let W,B,pts=[],hist=[],ep=0,cls=1,on=true,seen=false;
const rnd=()=>Math.random()*2-1;
function init(){W=[];B=[];for(let l=1;l<L.length;l++){W.push(Array.from({length:L[l]},()=>Array.from({length:L[l-1]},rnd)));B.push(Array.from({length:L[l]},()=>0))}ep=0;hist=[]}
function fwd(x){const A=[x];W.forEach((w,l)=>A.push(w.map((r,i)=>{const z=r.reduce((s,v,j)=>s+v*A[l][j],B[l][i]);return l===W.length-1?1/(1+Math.exp(-z)):Math.tanh(z)})));return A}
function train(){let loss=0,ok=0;const dW=W.map(w=>w.map(r=>r.map(()=>0))),dB=B.map(b=>b.map(()=>0));
for(const p of pts){const A=fwd([p.x,p.y]),o=A[A.length-1][0];loss-=p.c*Math.log(o+1e-7)+(1-p.c)*Math.log(1-o+1e-7);ok+=(o>.5)==p.c;
let d=[o-p.c];for(let l=W.length-1;l>=0;l--){d.forEach((v,i)=>{dB[l][i]+=v;A[l].forEach((a,j)=>dW[l][i][j]+=v*a)});if(l)d=A[l].map((a,j)=>(1-a*a)*d.reduce((s,v,i)=>s+v*W[l][i][j],0))}}
const lr=.25/pts.length;W.forEach((w,l)=>w.forEach((r,i)=>{B[l][i]-=lr*dB[l][i];r.forEach((_,j)=>r[j]-=lr*dW[l][i][j])}));ep++;return[loss/pts.length,ok/pts.length]}
function draw(m){const n=36,s=S/n;for(let i=0;i<n;i++)for(let j=0;j<n;j++){const o=fwd([(i+.5)/n*2-1,(j+.5)/n*2-1]).at(-1)[0];g.fillStyle=`rgb(${40+o*190|0},${50+o*140|0},${160-o*110|0})`;g.fillRect(i*s,j*s,s+1,s+1)}
for(const p of pts){g.fillStyle=p.c?'#ffd833':'#6f7bff';g.strokeStyle='#fff';g.beginPath();g.arc((p.x+1)*S/2,(p.y+1)*S/2,4.5,0,7);g.fill();g.stroke()}
if(m){$('ep').textContent=ep;$('ls').textContent=m[0].toFixed(3);$('ac').textContent=Math.round(m[1]*100)+'%';hist.push(m[0]);if(hist.length>150)hist.shift()}
lc.clearRect(0,0,300,90);lc.strokeStyle='#ffd833';lc.beginPath();const mx=Math.max(.7,...hist);hist.forEach((v,i)=>lc[i?'lineTo':'moveTo'](i*2,86-v/mx*80));lc.stroke()}
function data(k){pts=[];for(let i=0;i<120;i++){let x=rnd()*.9,y=rnd()*.9,c;if(k==='circle')c=+(Math.hypot(x,y)<.55);else if(k==='xor')c=+(x*y>0);else{c=i%2;const r=(i/120)*.85+.08,t=r*7+c*Math.PI;x=r*Math.cos(t);y=r*Math.sin(t)}pts.push({x,y,c})}init();draw()}
cv.addEventListener('pointerdown',e=>{const r=cv.getBoundingClientRect();pts.push({x:(e.clientX-r.left)/r.width*2-1,y:(e.clientY-r.top)/r.height*2-1,c:cls});draw()});
document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>{cls=+b.dataset.c;document.querySelectorAll('[data-c]').forEach(x=>x.classList.toggle('on',x===b))});
document.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>data(b.dataset.s));
$('rs').onclick=()=>{init();draw()};$('run').onclick=e=>{on=!on;e.target.textContent=on?'Pause':'Train'};
if(matchMedia('(prefers-reduced-motion:reduce)').matches){on=false;$('run').textContent='Train'}
new IntersectionObserver(l=>seen=l[0].isIntersecting).observe(cv);
data('circle');(function loop(){if(on&&seen&&ep<3000){let m;for(let i=0;i<6;i++)m=train();draw(m)}requestAnimationFrame(loop)})();

// ---- keyword retrieval ----
const K=[
['project projects built build made work','I have built four projects: Stockology AI Chatbot, Support Ticket Classifier, AI Face Attendance System and a Flappy Bird AI using DQN.'],
['rag llm llms chatbot stockology generative genai fastapi retrieval','Yes. I built the Stockology AI Chatbot with an LLM, Retrieval-Augmented Generation over website content and a FastAPI backend.'],
['ticket classifier classification support nlp text','Support Ticket Classifier sorts customer tickets into categories using text preprocessing, feature extraction and classification.'],
['face attendance vision opencv recognition image camera','AI Face Attendance System uses Python and OpenCV to recognise faces and record attendance.'],
['flappy bird dqn reinforcement game pytorch deep agent','Flappy Bird AI learns with a Deep Q-Network in PyTorch, using experience replay and Gymnasium.'],
['study studying college university education diploma cgpa where degree','I am doing a Diploma in Computer Science and Engineering at LNCT University, Bhopal (2024-2027), CGPA 7.92.'],
['skill skills language languages python stack tech know tools sql','My stack: Python, C, C++, SQL, PyTorch, OpenCV, Pandas, NumPy, FastAPI, Streamlit, Git.'],
['certificate certificates certification course hackathon achievement ideathon','Certifications: Prime (AI/ML) from Apna College, SQL Intermediate from HackerRank, and courses from Simplilearn and Scaler. I also took part in the AMD Slingshot Ideathon 2026.'],
['hire internship contact email reach job available','I am looking for an AI/ML internship. Email: raushankumarrajr64@gmail.com']];
const stop=new Set('a an the you your do does is are have has what which i me my of in on to and for with can tell about'.split(' '));
function ask(q){const t=[...new Set((q.toLowerCase().match(/[a-z+]+/g)||[]).filter(w=>!stop.has(w)))];
const R=K.map(([k,a])=>{const s=k.split(' ');return{a,n:t.filter(w=>s.includes(w)).length}}).filter(r=>r.n).sort((x,y)=>y.n-x.n).slice(0,2);
const box=$('ans');box.textContent='';(R.length?R:[{a:'No matching fact found. Try asking about projects, skills, education or internship.',n:0}]).forEach(r=>{const d=document.createElement('div'),s=document.createElement('small');d.textContent=r.a;s.textContent='keywords matched: '+r.n+' of '+t.length;d.append(s);box.append(d)})}
$('f').onsubmit=e=>{e.preventDefault();ask($('q').value)};
document.querySelectorAll('.ask .ctl button').forEach(b=>b.onclick=()=>{$('q').value=b.textContent;ask(b.textContent)});
})();
