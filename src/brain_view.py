import streamlit.components.v1 as components


def render_interactive_brain(height=560):
    """Render a stylized, interactive 3D brain illustration with Three.js.

    This is an educational illustration only. It is not reconstructed from
    the uploaded MRI and is not a patient-specific anatomical model.
    """
    html = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#0b1220;font-family:Arial,sans-serif}
#stage{width:100%;height:100%;position:relative}
#hint{position:absolute;left:14px;bottom:12px;color:#dbeafe;font-size:12px;background:rgba(15,23,42,.82);padding:8px 10px;border-radius:8px;pointer-events:none}
#error{color:#fecaca;padding:20px;font-size:14px}
canvas{display:block}
</style>
</head>
<body>
<div id="stage"><div id="hint">Drag to rotate · Scroll to zoom · Right-drag to pan</div></div>
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js';

const root=document.getElementById('stage');
const scene=new THREE.Scene();
scene.background=new THREE.Color(0x0b1220);
const camera=new THREE.PerspectiveCamera(34,root.clientWidth/root.clientHeight,0.1,100);
camera.position.set(0,1.0,7.6);
let renderer;
try {
  renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
} catch(e) {
  root.innerHTML='<div id="error">WebGL could not start. Enable browser hardware acceleration or try a recent version of Chrome or Edge.</div>';
  throw e;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
renderer.setSize(root.clientWidth,root.clientHeight);
renderer.outputColorSpace=THREE.SRGBColorSpace;
root.appendChild(renderer.domElement);

const controls=new OrbitControls(camera,renderer.domElement);
controls.target.set(0,-.05,0);
controls.enableDamping=true;
controls.dampingFactor=.07;
controls.minDistance=4.0;
controls.maxDistance=12;

scene.add(new THREE.HemisphereLight(0xf3e8ee,0x29364d,2.1));
const key=new THREE.DirectionalLight(0xffffff,2.4);key.position.set(4,5,7);scene.add(key);
const fill=new THREE.DirectionalLight(0xffb5c2,1.0);fill.position.set(-5,1,3);scene.add(fill);
const rim=new THREE.DirectionalLight(0x79bfff,1.3);rim.position.set(0,3,-5);scene.add(rim);

const brain=new THREE.Group();
scene.add(brain);
const cortexMat=new THREE.MeshStandardMaterial({color:0xd995a2,roughness:.82,metalness:0.0});
const grooveMat=new THREE.MeshStandardMaterial({color:0x985e70,roughness:1,transparent:true,opacity:.62});
const detailMat=new THREE.MeshStandardMaterial({color:0xc47d8c,roughness:.9});

function makeHemisphere(side){
  const rx=.76, ry=1.02, rz=1.28, cx=side*.39;
  const geometry=new THREE.SphereGeometry(1,96,72);
  const pos=geometry.attributes.position;
  for(let i=0;i<pos.count;i++){
    const x=pos.getX(i), y=pos.getY(i), z=pos.getZ(i);
    const theta=Math.atan2(z,x);
    const lat=Math.asin(Math.max(-1,Math.min(1,y)));
    const ripple=1 + .012*Math.sin(7*theta+4*lat) + .009*Math.sin(11*lat-5*theta);
    pos.setXYZ(i,x*rx*ripple,y*ry*ripple,z*rz*ripple);
  }
  geometry.computeVertexNormals();
  const hemisphere=new THREE.Mesh(geometry,cortexMat);
  hemisphere.position.x=cx;
  brain.add(hemisphere);

  // Fine curved sulci-like surface lines give the cortex visible detail.
  for(let j=0;j<7;j++){
    const baseLat=-.82+j*.255;
    const points=[];
    for(let k=0;k<=180;k++){
      const t=(k/180)*Math.PI*2;
      const lat=baseLat+.075*Math.sin(3*t+j*.8)+.025*Math.sin(7*t-j);
      const radial=1.008;
      points.push(new THREE.Vector3(
        cx+Math.cos(lat)*Math.cos(t)*rx*radial,
        Math.sin(lat)*ry*radial,
        Math.cos(lat)*Math.sin(t)*rz*radial
      ));
    }
    const curve=new THREE.CatmullRomCurve3(points);
    const line=new THREE.Mesh(new THREE.TubeGeometry(curve,180,.012,5,false),grooveMat);
    brain.add(line);
  }
  // A few shorter curved folds add branching detail on the lateral surface.
  for(let j=0;j<5;j++){
    const points=[];
    for(let k=0;k<=48;k++){
      const t=-.9+(k/48)*1.8;
      const lat=-.55+j*.26+.10*Math.sin(t*2+j);
      const ang=(side>0?0:Math.PI)+.22*Math.sin(t*2+j*.7);
      points.push(new THREE.Vector3(
        cx+Math.cos(lat)*Math.cos(ang)*rx*1.012,
        Math.sin(lat)*ry*1.012,
        Math.cos(lat)*Math.sin(ang)*rz*1.012+t*.18
      ));
    }
    const curve=new THREE.CatmullRomCurve3(points);
    brain.add(new THREE.Mesh(new THREE.TubeGeometry(curve,60,.014,5,false),grooveMat));
  }
}
makeHemisphere(-1);
makeHemisphere(1);

// Cerebellum sits posterior/inferior, represented by two rounded lobes.
for(const side of [-1,1]){
  const lobe=new THREE.Mesh(new THREE.SphereGeometry(1,48,36),detailMat);
  lobe.scale.set(.43,.31,.42);
  lobe.position.set(side*.32,-.88,-.92);
  brain.add(lobe);
}
// Brainstem extends inferiorly from the center.
const stem=new THREE.Mesh(
  new THREE.CapsuleGeometry(.19,.72,8,24),
  new THREE.MeshStandardMaterial({color:0xb97888,roughness:.9})
);
stem.position.set(0,-1.34,-.48);
stem.rotation.x=-.12;
brain.add(stem);

// Faint midline fissure marker.
const fissure=new THREE.Mesh(
  new THREE.BoxGeometry(.025,1.55,.035),
  new THREE.MeshStandardMaterial({color:0x75495a,roughness:1})
);
fissure.position.set(0,.05,.03);
brain.add(fissure);

const floor=new THREE.GridHelper(8,24,0x263b59,0x17263b);
floor.position.y=-2.05;
scene.add(floor);

function resize(){
  const w=root.clientWidth,h=root.clientHeight;
  camera.aspect=w/h;
  camera.updateProjectionMatrix();
  renderer.setSize(w,h);
}
window.addEventListener('resize',resize);
function animate(){
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene,camera);
}
animate();
</script>
</body>
</html>
"""
    components.html(html, height=height, scrolling=False)
