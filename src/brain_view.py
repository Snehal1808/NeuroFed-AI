import streamlit.components.v1 as components


def render_interactive_brain(height=520):
    """Render an interactive, illustrative 3D brain using Three.js.

    This is an anatomical-style illustration, not a reconstruction of the
    uploaded MRI or a patient-specific brain segmentation.
    """
    html = r"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#0b1220;font-family:Arial,sans-serif}
#stage{width:100%;height:100%;position:relative}
#hint{position:absolute;left:14px;bottom:12px;color:#cbd5e1;font-size:12px;background:rgba(15,23,42,.78);padding:8px 10px;border-radius:8px;pointer-events:none}
#error{color:#fecaca;padding:20px;font-size:14px}
</style>
</head>
<body>
<div id="stage"><div id="hint">Drag to rotate · Scroll to zoom · Right-drag to pan</div></div>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
  }
}
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/controls/OrbitControls.js';

const root=document.getElementById('stage');
const scene=new THREE.Scene();
scene.background=new THREE.Color(0x0b1220);
const camera=new THREE.PerspectiveCamera(38,root.clientWidth/root.clientHeight,0.1,100);
camera.position.set(0,1.2,7.5);
let renderer;
try {
 renderer=new THREE.WebGLRenderer({antialias:true,alpha:false});
} catch (error) {
 root.innerHTML='<div id="error">The 3D view could not start because WebGL is unavailable or blocked in this browser. Try enabling hardware acceleration or using a recent version of Chrome or Edge.</div>';
 throw error;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
renderer.setSize(root.clientWidth,root.clientHeight);
renderer.outputColorSpace=THREE.SRGBColorSpace;
root.appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);
controls.enableDamping=true; controls.dampingFactor=.06; controls.minDistance=4.2; controls.maxDistance=12;
scene.add(new THREE.HemisphereLight(0xdcecff,0x26334d,2.0));
const key=new THREE.DirectionalLight(0xffffff,2.2);key.position.set(4,5,6);scene.add(key);
const rim=new THREE.DirectionalLight(0x70b7ff,1.2);rim.position.set(-5,1,-4);scene.add(rim);
const brain=new THREE.Group();scene.add(brain);
const material=new THREE.MeshStandardMaterial({color:0xd58c91,roughness:.78,metalness:.02});
function brainGeometry(side){
 const geo=new THREE.SphereGeometry(1,112,88);
 const p=geo.attributes.position;
 for(let i=0;i<p.count;i++){
   let x=p.getX(i),y=p.getY(i),z=p.getZ(i);
   const theta=Math.atan2(z,x), phi=Math.acos(Math.max(-1,Math.min(1,y)));
   const fold=(Math.sin(18*theta+3*Math.sin(5*phi))+0.48*Math.sin(29*phi+2*Math.cos(7*theta))+0.22*Math.sin(37*theta-11*phi))/1.7;
   const ridge=1+0.035*fold;
   x*=1.48*ridge; y*=1.18*ridge; z*=1.02*ridge;
   x=side*Math.max(.035,Math.abs(x));
   p.setXYZ(i,x,y,z);
 }
 geo.computeVertexNormals();return geo;
}
for(const side of [-1,1]){
 const hemi=new THREE.Mesh(brainGeometry(side),material);
 hemi.position.x=side*.035;brain.add(hemi);
}
// Cerebellum: a separate posterior rounded structure for visual orientation.
const cereb=new THREE.Mesh(new THREE.SphereGeometry(1,48,36),new THREE.MeshStandardMaterial({color:0xb8757f,roughness:.86}));
cereb.scale.set(.66,.42,.55);cereb.position.set(0,-.92,-.72);brain.add(cereb);
// Brainstem illustration.
const stem=new THREE.Mesh(new THREE.CylinderGeometry(.19,.28,.95,32),new THREE.MeshStandardMaterial({color:0xb8757f,roughness:.85}));
stem.position.set(0,-1.35,-.35);stem.rotation.x=-.12;brain.add(stem);
// Midline marker makes the two hemispheres legible without implying a scan.
const midline=new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,.9,0),new THREE.Vector3(0,-.75,.1)]),new THREE.LineBasicMaterial({color:0x6f4655,transparent:true,opacity:.65}));
brain.add(midline);
const grid=new THREE.GridHelper(8,20,0x263b59,0x17263b);grid.position.y=-2.05;scene.add(grid);
function resize(){const w=root.clientWidth,h=root.clientHeight;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h);}
window.addEventListener('resize',resize);
function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);}
animate();
</script>
</body>
</html>
"""
    components.html(html, height=height, scrolling=False)
