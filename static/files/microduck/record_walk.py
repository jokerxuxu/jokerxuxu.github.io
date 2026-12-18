"""Serve the local Duck/Walk build with an in-browser recorder."""
import json
import runpy
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

root = Path(__file__).resolve().parents[2]
dist = root / "mjswan_playground/dist/microduck"
server = next(root.glob("official/01-*/02-mjswan-*/serve_mjswan.py"))
Base = runpy.run_path(str(server))["MjswanHandler"]
manifest = json.loads((dist / "manifest.json").read_text())
duck = next(s for s in manifest["projects"][0]["scenes"] if s["id"] == "duck")
walk = next(m for m in duck["mdps"] if m["id"] == "walk")
for item in walk["commands"]["twist"]["ui"]["inputs"]:
    if item["name"] == "lin_vel_x":
        item["default"] = 0.2
for group in duck.values():
    if isinstance(group, dict):
        for key in ("enable_reflections", "enable_shadows"):
            if key in group:
                group[key] = False

panel = """
<button id="recDuck" style="position:fixed;top:12px;left:12px;z-index:99999;background:#075967;color:white;padding:10px;border-radius:8px">开始录像</button>
<script>
const btn=document.querySelector('#recDuck');
let rec;
btn.onclick=()=>{
 if(rec && rec.state==='recording'){rec.stop();btn.disabled=true;return}
 try {
 const c=[...document.querySelectorAll('canvas')].sort((a,b)=>b.clientWidth*b.clientHeight-a.clientWidth*a.clientHeight)[0];
 if(!c?.clientWidth) throw Error('等待场景加载');
 const stream=c.captureStream(30), chunks=[];
 rec=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:5000000});
 rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
 rec.onstop=()=>{
   stream.getTracks().forEach(t=>t.stop());
   btn.disabled=false;btn.textContent='开始录像';
   if(!chunks.length){alert('没有捕获到画面');return}
   const link=document.createElement('a');
   link.href=URL.createObjectURL(new Blob(chunks,{type:'video/webm'}));
   link.download='duck_walk_'+Date.now()+'.webm';link.click();
   setTimeout(()=>URL.revokeObjectURL(link.href),60000);
 };
 rec.start(1000);btn.textContent='停止并下载';
 } catch(e){alert(e.message)}
};
</script>
"""
index = (dist / "index.html").read_text().replace("</body>", panel + "</body>")


class Handler(Base):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            data, mime = index.encode(), "text/html; charset=utf-8"
        elif path == "/manifest.json":
            data, mime = json.dumps(manifest).encode(), "application/json"
        else:
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8093), partial(Handler, directory=str(dist))) as http:
        print("http://127.0.0.1:8093/   Duck / Walk   Forward 0.20 m/s")
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
