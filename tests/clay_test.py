"""Clay references, local-only operation and optional Qwen conditioning."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock
from PIL import Image, ImageDraw

pkg=ModuleType("clay_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
from clay_test import clay, memory
sys.path.insert(0,str(Path(pkg.__path__[0])/"workers"))
import clay_worker


class ClayTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp=Path(tmp.name)
        self.art=Image.new("RGBA",(224,144),(0,0,0,0))
        draw=ImageDraw.Draw(self.art)
        draw.ellipse((18,16,205,137),fill="#46a688")
        draw.rectangle((50,56,89,80),fill="#ffff00")
        self.opts=dict(method="CPU relief",strength=70,size=1024,steps=25,seed=56,profile="Auto",
                       output=self.temp,report=Mock(),cancel=lambda:False,offload=Mock(),device=None)

    def test_no_installation_or_gpu(self):
        with patch.object(clay.Runtime,"local",side_effect=AssertionError),patch.object(clay,"worker") as launch:
            result,details=clay.make(self.art,**self.opts)
            launch.assert_not_called()
            self.opts["offload"].assert_not_called()
        self.assertEqual(result.size,self.art.size)
        self.assertEqual(result.getchannel("A").tobytes(),self.art.getchannel("A").tobytes())
        self.assertEqual(result.getchannel("B").tobytes(),result.getchannel("R").tobytes())
        self.assertEqual(details["method"],"CPU relief")
        self.assertFalse(list(self.temp.iterdir()))
        self.assertNotEqual(result.tobytes(),clay.relief(self.art,0,1024).tobytes())

    def test_fallback_and_explicit_request(self):
        with patch.object(clay.Runtime,"local",side_effect=FileNotFoundError):
            self.opts.update(method="Auto")
            _,details=clay.make(self.art,**self.opts)
            self.assertIn("not configured", details["reason"])
            self.opts.update(method="Qwen Image 2.1")
            with self.assertRaises(FileNotFoundError):
                clay.make(self.art,**self.opts)

    def test_blank_and_cancel(self):
        with self.assertRaises(ValueError):
            clay.make(Image.new("RGBA",(300,200)),**self.opts)
        self.opts.update(cancel=lambda:True)
        with self.assertRaises(InterruptedError):
            clay.make(self.art,**self.opts)

    def test_profile_dispatch_and_cleanup(self):
        self.opts.update(method="Auto",runtime=Mock())
        with patch.object(clay,"qwen_missing",return_value=[]),patch.object(memory,"plan") as plan:
            plan.return_value=(memory.Card(),memory.POLICIES[0])
            _,details=clay.make(self.art,**self.opts)
            self.assertEqual(details["method"],"CPU relief")
            plan.return_value=(memory.Card("large",16380,14200,"CUDA","GPU-test"),memory.POLICIES[2])
            def run(rt,stage,job,work,*args):
                self.assertEqual(stage,"clay")
                self.assertEqual(job["profile"],"Full Quality")
                self.assertEqual(job["seed"],56)
                self.assertEqual(job["_cuda_visible"],"GPU-test")
                self.assertTrue(job["image"].is_file())
                self.art.save(job["out"])
            with patch.object(clay,"worker",run):
                result,details=clay.make(self.art,**self.opts)
            self.assertEqual(result.size,self.art.size)
            self.assertEqual(details["method"],"Qwen Image 2.1")
            self.assertEqual([f.name for f in self.temp.iterdir()],["_logs"])

    def test_qwen_alignment(self):
        self.assertEqual(clay_worker.dimensions(640,640,1536),(1536,1536))
        width,height=clay_worker.dimensions(512,768,1024)
        self.assertEqual((width%32,height%32),(0,0))
        self.assertAlmostEqual(width/height,2/3,delta=.03)
        with self.assertRaises(ValueError):
            clay_worker.dimensions(4096,32,1536)


if __name__=="__main__":
    unittest.main()
