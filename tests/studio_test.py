"""Offline checks for local preview permissions, safe rendering, retries and cancellation."""
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

pkg = ModuleType("test_studio")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
from test_studio import pipeline, viewer, gallery


def triangle(path):
    pos = struct.pack("<9f", 0,0,0, 1,0,0, 0,1,0)
    blob = pos + struct.pack("<4H", 0,1,2,0)
    doc = dict(asset={"version":"2.0"}, buffers=[dict(byteLength=len(blob))],
               bufferViews=[dict(buffer=0,byteLength=36),dict(buffer=0,byteOffset=36,byteLength=6)],
               accessors=[dict(bufferView=0,type="VEC3",componentType=5126,count=3),
                          dict(bufferView=1,type="SCALAR",componentType=5123,count=3)],
               meshes=[dict(primitives=[dict(indices=1,attributes=dict(POSITION=0))])])
    encoded = json.dumps(doc).encode()
    encoded += b" " * (-len(encoded) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF",2,28+len(encoded)+len(blob),len(encoded),b"JSON")
                     +encoded+struct.pack("<I4s",len(blob),b"BIN\0")+blob)


class StudioTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.ctx = MagicMock()
        self.cfg = NS(outputs_path=self.root,host="127.0.0.1",base_url="",multiuser=True)
        self.ctx.config.get.return_value = self.cfg
        self.ctx.images._viewer.return_value = NS(is_admin=True)
        self.field = NS(image_name="stored.png")
        self.ctx.images.get_dto.return_value = self.field
        self.parent = self.root/"3DStudio"
        self.folder = self.parent/"Asset-20261220-203000-1234abcd"
        self.folder.mkdir(parents=True)
        self.model = self.folder/"Asset.glb"
        self.info = dict(studio_version="1.1.0",model=self.model.name,preview="Preview.png")
        self.asset = {"asset":self.folder.name+"/Asset.glb"}
        self.ctx.images.get_metadata.return_value = NS(root=dict(studio3d=self.asset))
        triangle(self.model)
        self.image = Image.new("RGB",(64,64),"green")
        self.image.save(self.folder/"Preview.png")
        (self.folder/"Settings.json").write_text(json.dumps(self.info))
        self.page = self.folder/"Viewer.html"

    def test_authorized_original_required(self):
        with self.assertRaisesRegex(ValueError, "Gallery.json"):
            gallery.resolve(self.ctx,self.field)
        gallery.bind(self.folder,"copied.png")
        with self.assertRaisesRegex(ValueError, "original"):
            gallery.resolve(self.ctx,self.field)
        gallery.bind(self.folder,self.field.image_name)
        self.assertEqual(gallery.resolve(self.ctx,self.field)[0],self.model)
        self.ctx.images.get_dto.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            gallery.resolve(self.ctx,self.field)

    def test_legacy_pixels_checked(self):
        self.info["studio_version"]="1.0.0"
        (self.folder/"Settings.json").write_text(json.dumps(self.info))
        self.ctx.images.get_pil.return_value=self.image
        self.assertEqual(gallery.resolve(self.ctx,self.field)[0],self.model)
        self.ctx.images.get_pil.return_value=Image.new("RGB",(64,64),"red")
        with self.assertRaisesRegex(ValueError,"pixels"):
            gallery.resolve(self.ctx,self.field)

    def test_no_untrusted_paths(self):
        for name in ["foo.glb","../"+self.asset["asset"],str(self.model),
                     self.folder.name+"/Other.glb",None,{"path":"blob"}]:
            self.asset["asset"]=name
            with self.assertRaises(ValueError):
                gallery.resolve(self.ctx,self.field)

    def test_offline_and_escaped(self):
        viewer.write_viewer(self.page,self.model,name="</script><img src=x>")
        page = self.page.read_text("utf-8")
        self.assertNotIn("</script><img src=x>",page)
        self.assertNotIn("@@MODEL@@",page)
        self.assertIn("connect-src 'none'",page)
        self.assertNotIn("<script src=",page)
        self.assertFalse(self.page.with_suffix(".html.part").exists())

    @unittest.skipUnless(sys.platform=="win32","Windows desktop")
    def test_only_local_admin_can_launch(self):
        viewer.write_viewer(self.page)
        with patch("os.startfile") as launcher:
            self.assertFalse(viewer.open_local_viewer(self.ctx,self.model,self.parent))
            self.assertFalse(viewer.open_local_viewer(self.ctx,self.page,self.root))
            self.cfg.host="0.0.0.0"
            self.assertFalse(viewer.open_local_viewer(self.ctx,self.page,self.parent))
            self.cfg.host="localhost"
            self.cfg.base_url="/proxy"
            self.assertFalse(viewer.open_local_viewer(self.ctx,self.page,self.parent))
            self.cfg.base_url=""
            self.ctx.images._viewer.return_value = NS(is_admin=False)
            self.assertFalse(viewer.open_local_viewer(self.ctx,self.page,self.parent))
            self.ctx.images._viewer.return_value = NS(is_admin=True)
            self.assertTrue(viewer.open_local_viewer(self.ctx,self.page,self.parent))
            launcher.assert_called_once_with(str(self.page),"open")

    def simulate(self, fail, reuse=False, cancel=False):
        actions=[]
        def worker(runtime,stage,cfg,*args):
            actions.append(stage)
            if stage == fail:
                if cancel:
                    raise InterruptedError()
                raise RuntimeError("interrupted texture stage")
            if stage == "mesh":
                triangle(cfg["out"])
                self.image.save(cfg["preview"])
            if stage=="proxy":
                triangle(cfg["out"])
            return .1
        runtime=MagicMock()
        runtime.cache=self.root
        with patch.object(pipeline,"worker",worker):
            folder,info=pipeline.run(self.image,None,pipeline.Options(resolution=0,texture="UltraTex Plus"),
                                     self.root/"outputs",runtime=runtime,source_glb=self.model if reuse else None)
        return folder,info,actions

    def test_paint_failure_keeps_clay(self):
        folder,info,actions=self.simulate("diagonal")
        self.assertEqual(actions,["cutout","vecshape","mesh","neural","diagonal","proxy"])
        self.assertTrue((folder/info["viewer"]).is_file())
        self.assertEqual((folder/info["model"]).read_bytes(),self.model.read_bytes())
        self.assertFalse(info["textured"])
        self.assertIsNone(info["base_color"])
        self.assertTrue(any("Clay saved" in note for note in info["warnings"]))

    def test_repaint_failure_does_not_publish(self):
        before=self.model.read_bytes()
        with self.assertRaisesRegex(RuntimeError,"interrupted texture"):
            self.simulate("neural",reuse=True)
        self.assertEqual(before,self.model.read_bytes())
        self.assertEqual([p.name for p in (self.root/"outputs").iterdir()],["_logs"])

    def test_cancel_discards_partial_outputs(self):
        with self.assertRaises(InterruptedError):
            self.simulate("bake",cancel=True)
        self.assertEqual([p.name for p in (self.root/"outputs").iterdir()],["_logs"])
        self.assertFalse(pipeline.GPU_LOCK.locked())


if __name__=="__main__":
    unittest.main()
