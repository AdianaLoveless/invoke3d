"""Camera order, routing, handoff and resource controls without loading any model."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw

pkg=ModuleType("geometry_test")
pkg.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__]=pkg
from geometry_test import pipeline as p, memory as m, views


class Captured(Exception):
    pass


def tiles():
    return [Image.new("RGB",(64,64),c) for c in ("red","green","blue","yellow")]


def sheet(grid=False):
    image=Image.new("RGB",(128,128) if grid else (256,64))
    for i, view in enumerate(tiles()):
        image.paste(view, (64*(i%2),64*(i//2)) if grid else (64*i,0))
    return image


class MultiViewTests(unittest.TestCase):
    def test_every_layout(self):
        for mode,src,sides in (("Pixal3D strip",sheet(),None), ("Pixal3D grid",sheet(True),None),
                               ("Pixal3D separate",tiles()[0],tiles()[1:])):
            with self.subTest(mode=mode):
                colors,guides=views.unpack(src,None,mode,sides)
                self.assertEqual([c.getpixel((0,0)) for c in colors],[c.getpixel((0,0)) for c in tiles()])
                self.assertEqual(len(colors),4)
                self.assertTrue(all(a is b for a,b in zip(colors,guides)))

    def test_strip_gutters(self):
        for bg in ("black","white",(0,0,0,0)):
            image=Image.new("RGBA",(1000,365),bg)
            draw=ImageDraw.Draw(image)
            for x,end in ((15,300),(336,418),(447,780),(841,940)):
                draw.rectangle((x,32,end,322), fill="purple")
            cuts=views.strip_cuts(image)
            self.assertTrue(300<cuts[1]<336 and 418<cuts[2]<447 and 780<cuts[3]<841,cuts)
            self.assertEqual(sum(im.width for im in views.split_sheet(image,"Pixal3D strip")),1000)

    def test_bad_sheet_and_missing_images(self):
        for mode in ("Pixal3D strip","Pixal3D separate","unsupported"):
            with self.assertRaises(ValueError):
                views.unpack(tiles()[0],None,mode)
        with self.assertRaises(ValueError):
            views.unpack(Image.new("RGB",(63,64)),None,"Pixal3D grid")

    def route(self, opts, *, fail=False, guide=False, capacity=24576, fail_coarse=False):
        steps=[]
        card=m.Card("example", capacity, capacity-1024,"CUDA","GPU-example")
        samples=[]
        def record(rt, stage, cfg, scratch, *args):
            steps.append((stage, cfg))
            self.assertEqual(cfg["_cuda_visible"],"GPU-example")
            if stage=="coarse":
                samples.extend([Image.open(f["image"]).convert("RGB").getpixel((0,0))
                                for f in steps[0][1]["pairs"]])
                if fail_coarse and cfg["resolution"]>512:
                    raise p.WorkerMemoryError("COARSE_LIMIT")
            if stage=="mesh":
                raise Captured()
            if fail and stage=="refine" and sum(s=="refine" for s,_ in steps)==1:
                raise p.WorkerMemoryError("CUDA out of memory")
            return .1
        with TemporaryDirectory() as temp,patch.object(p,"worker",record),patch.object(m,"detect",return_value=card):
            expected = p.WorkerMemoryError if fail and opts.profile!="Auto" else Captured
            with self.assertRaises(expected):
                p.run(sheet(),sheet() if guide else None,opts,temp,runtime=MagicMock())
            self.assertEqual([x.name for x in Path(temp).iterdir()],["_logs"])
            self.assertFalse(p.GPU_LOCK.locked())
        return steps,samples

    def test_whole_sheet_to_both_models(self):
        steps,samples=self.route(p.Options(source_mode="Pixal3D strip",watertight=True,save_raw=True,
                                         resolution=1536,sampler="native",refine_steps=15),guide=True)
        self.assertEqual([s for s,_ in steps], ["cutout","coarse","refine","watertight","mesh"])
        cfg=dict(steps)
        self.assertEqual(samples[::2],[c.getpixel((0,0)) for c in tiles()])
        for worker,name in (("coarse","color"),("refine","clay")):
            self.assertEqual([p.stem for p in cfg[worker]["views"]],
                             [name,name+"_left",name+"_back",name+"_right"])
        self.assertEqual(cfg["coarse"]["resolution"],1536)
        self.assertEqual(cfg["refine"]["sampler"],"native")
        self.assertEqual(cfg["refine"]["gpu_memory"],"24 GB")
        self.assertEqual(cfg["refine"]["max_tokens"],300000)
        self.assertEqual(cfg["watertight"]["device"],"cuda")
        self.assertEqual(cfg["watertight"]["proxy_points"],12_000_000)
        self.assertEqual(cfg["watertight"]["mesh"],cfg["refine"]["out"])
        self.assertEqual(cfg["watertight"]["raw_out"].name,"Sculpt-raw.glb")
        self.assertIsNone(cfg["mesh"]["raw_out"])
        self.assertFalse(cfg["mesh"]["cleanup"])
        self.assertEqual(cfg["mesh"]["mesh"],cfg["watertight"]["out"])
        self.assertEqual(cfg["mesh"]["audit"].name,"topology.json")

    def test_balanced_multiview(self):
        steps,_=self.route(p.Options(source_mode="Pixal3D strip",resolution=1536),capacity=12288)
        cfg=dict(steps)
        self.assertEqual(cfg["refine"]["max_tokens"],160000)
        self.assertEqual(cfg["coarse"]["resolution"],1024)
        self.assertEqual(cfg["coarse"]["views"],cfg["refine"]["views"])
        self.assertEqual(len(cfg["cutout"]["pairs"]),4)

    def test_lean_trellis(self):
        steps,_=self.route(p.Options(source_mode="TRELLIS.2",watertight=True),capacity=8188)
        cfg=dict(steps)
        self.assertEqual(cfg["watertight"]["device"],"cpu")
        self.assertEqual(cfg["coarse"]["engine"],"trellis2")
        self.assertNotIn("views",cfg["refine"])
        self.assertNotIn("vecshape",cfg)
        self.assertEqual(cfg["refine"]["max_tokens"],80000)

    def test_retry_only_the_failed_stage(self):
        steps,_=self.route(p.Options(source_mode="Pixal3D strip"),fail=True,capacity=12288)
        self.assertEqual([s for s,_ in steps],["cutout","coarse","refine","refine","mesh"])
        self.assertEqual([cfg["gpu_memory"] for stage,cfg in steps if stage=="refine"],["8 GB","6 GB"])
        steps,_=self.route(p.Options(profile="Balanced"),fail=True,capacity=12288)
        self.assertEqual([s for s,_ in steps],["cutout","vecshape","refine"])

    def test_retry_automatic_base_keeps_output_resolution(self):
        steps,_=self.route(p.Options(source_mode="Pixal3D strip",resolution=1536),fail_coarse=True)
        self.assertEqual([cfg["resolution"] for stage,cfg in steps if stage=="coarse"],[1536,1024,512])
        self.assertEqual(dict(steps)["refine"]["resolution"],1536)
        self.assertEqual(dict(steps)["refine"]["gpu_memory"],"24 GB")
        with self.assertRaises(p.WorkerMemoryError):
            self.route(p.Options(source_mode="TRELLIS.2",coarse_resolution=1024),fail_coarse=True)

    def test_only_known_precision_fields_saved(self):
        with TemporaryDirectory() as temp:
            file=Path(temp)/"job.log"
            file.write_text('REFINE_INFO broken\nREFINE_INFO {"weights":"bf16","compute":"fp16","path":"private"}\n')
            self.assertEqual(p.refinement_info(file),dict(weights="bf16",compute="fp16"))

    def test_template_reproducibility(self):
        sys.path.insert(0,str(Path(pkg.__path__[0])/"examples"))
        from build_workflows import build, ROOT
        produced=dict(build())
        self.assertEqual(len(produced),10)
        for title, template in produced.items():
            path=ROOT/"workflows"/f"3D Studio - {title}.json"
            self.assertEqual(json.loads(path.read_text("utf-8")),template)
            self.assertEqual(template["author"],"AdianaLoveless")
            self.assertFalse(template["nodes"][0]["data"]["useCache"])


if __name__=="__main__":
    unittest.main()
