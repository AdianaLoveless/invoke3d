"""Profile selection, true CUDA mapping, graceful fallback and offload order."""
import os
import sys
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memory as m


class Profiles(unittest.TestCase):
    def test_boundaries(self):
        for total, free, wanted in [(0, 0, "Low VRAM"), (6100, 5600, "Low VRAM"),
            (8188, 7600, "Low VRAM"), (10236, 8600, "Balanced"), (12288, 10900, "Balanced"),
            (16380, 13400, "Full Quality"), (24564, 21500, "Maximum Detail"),
            (24564, 12100, "Balanced"), (49152, 5400, "Low VRAM"),
            (16384, 12799, "Balanced"), (24576, 19455, "Full Quality")]:
            with self.subTest(total=total, free=free):
                policy=m.choose("Auto", m.Card("example",total,free))
                self.assertEqual(policy.name, wanted)
                self.assertGreaterEqual(policy.texture_limit-policy.texture_cache, 5376)
                if policy.min_free:
                    self.assertGreater(policy.min_free,policy.texture_limit)

    def test_manual_limits(self):
        self.assertEqual(m.choose("Low VRAM",m.Card("big",24576,20000)).direct,"6 GB")
        with self.assertRaisesRegex(ValueError,"Choose Auto"):
            m.choose("Full Quality",m.Card("busy",24576,9000))
        with self.assertRaises(ValueError):
            m.choose("unrecognised",m.Card())

    def test_recheck_after_offload(self):
        before=m.Card("loaded",16380,3050)
        after=m.Card("free",16380,14200)
        release=Mock()
        with patch.object(m,"detect",side_effect=[before,after]) as detect:
            card,p=m.plan("Auto",NS(type="cuda",index=0),release)
            self.assertEqual(card,after)
            self.assertEqual(p.name,"Full Quality")
            self.assertEqual(detect.call_count,2)
            release.assert_called_once_with(13312*2**20)

    def test_torch_selected_device(self):
        fake=Mock()
        fake.cuda.mem_get_info.return_value=(10500*2**20,12280*2**20)
        fake.cuda.get_device_properties.return_value=NS(name="Second",uuid="GPU-fake")
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"5,2"}), patch.dict(sys.modules,{"torch":fake}), \
             patch.object(subprocess,"run",side_effect=AssertionError):
            card=m.detect(NS(type="cuda",index=1))
            self.assertEqual(card.visible,"GPU-fake")
            self.assertEqual(card.name,"Second")
            self.assertEqual(card.free_mib,10500)
            fake.cuda.mem_get_info.assert_called_with(1)
            self.assertNotIn("GPU-fake",str(m.record(card,m.POLICIES[1])))
            fake.cuda.get_device_properties.return_value=NS(name="Second")
            self.assertEqual(m.detect(NS(type="cuda",index=1)).visible,"2")

    def test_cli_and_missing_driver(self):
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"3,1"}), patch.dict(sys.modules,{"torch":None}), \
             patch.object(subprocess,"run") as cli:
            cli.return_value.stdout='GPU-abc, "Device, Example", 24576, 21504\n'
            card=m.detect(NS(type="cuda",index=1))
            self.assertEqual(card.visible,"GPU-abc")
            self.assertEqual(card.name,"Device, Example")
            self.assertEqual(cli.call_args.args[0][2],"1")
            for bad in ("", "N/A", "GPU-abc, x, 8, 9", "GPU-abc, x, N/A, N/A"):
                cli.return_value.stdout=bad
                self.assertEqual(m.plan("Auto")[1],m.POLICIES[0])
            cli.side_effect=FileNotFoundError
            self.assertEqual(m.plan("Auto")[1],m.POLICIES[0])
            cli.side_effect=subprocess.TimeoutExpired("nvidia-smi",4)
            self.assertEqual(m.plan("Auto")[1],m.POLICIES[0])

    def test_disabled_cuda_stays_disabled(self):
        with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"-1"}), patch.object(subprocess,"run") as cli:
            self.assertIsNone(m.detect().visible)
            self.assertIsNone(m.detect(NS(type="cpu")).visible)
            cli.assert_not_called()


if __name__=="__main__":
    unittest.main()
