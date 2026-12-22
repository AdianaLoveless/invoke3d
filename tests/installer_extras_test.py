"""Offline coverage for the primary worker installer. No model weights or GPU needed."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installer import extras
from installer.io_support import Context, sha256


class ExtrasTests(unittest.TestCase):
    def test_profiles_are_independent(self):
        full = {'vecshape', 'cutout', 'direct', 'ultratex', 'wtivo', 'bf16', 'pixal3d', 'trellis2'}
        base = {'vecshape', 'cutout'}
        for features in [base, full, {'wtivo'}, {'ultratex'}]:
            pins = extras.requirements(features)
            self.assertEqual(len(pins), len(set(pins)))
            for pin in pins:
                self.assertRegex(pin, r'^[\w-]+==[\d.]+$')
                self.assertFalse(pin.lower().startswith(('comfy', 'torch')))
            names = {pin.split('==')[0] for pin in pins}
            self.assertEqual('moderngl' in names, 'ultratex' in features)
            self.assertEqual('trimesh' in names, 'wtivo' in features)
            self.assertEqual('transformers' in names, 'vecshape' in features)
            compile(extras.smoke(features), '<worker-check>', 'exec')
        ctx = Context('.', {'cutout', 'direct'})
        with patch.object(ctx, 'fetch', side_effect=AssertionError('Unexpected download')):
            extras.install(ctx)

    def test_only_selected_libraries_extracted(self):
        cases = {
            'vecshape': ['vecshape/__init__.py', 'vecshape/models/decoder.py', 'LICENSE'],
            'ultratex': ['core/conditions.py', 'vendor/sparse_attention/core.py',
                         'vendor/UPSTREAM_LICENSE', 'THIRD_PARTY_NOTICES.md'],
            'wtivo': ['wtivo.py', 'NOTICE', 'LICENSES/LICENSE.txt', 'build/' + extras._RAR],
        }
        excluded = ['nodes.py', '__init__.py', 'web/controls.js', 'workflows/default.json',
                    'build/cellocut_gpupr_fast.pyd', 'comfy_node.py', 'setup.cmd']
        for key, expected in cases.items():
            with self.subTest(feature=key), tempfile.TemporaryDirectory() as temp:
                ctx = Context(temp, {key}, log=lambda line: None)
                repo, rev, digest, folder = extras._SOURCES[key]
                self.assertRegex(rev, r'^[0-9a-f]{40}$')
                self.assertRegex(digest, r'^[0-9a-f]{64}$')
                test_zip = Path(temp) / f'{repo}-{rev}.zip'
                with zipfile.ZipFile(test_zip, 'w') as archive:
                    for name in expected + excluded:
                        archive.writestr(f'{repo}-{rev}/{name}', b'test')
                with patch.object(ctx, 'fetch', return_value=test_zip) as fetch, \
                        patch.object(extras, '_install_native') as native:
                    extras.install(ctx)
                    fetch.assert_called_once_with(f'https://codeload.github.com/Mstafa-awad/{repo}/zip/{rev}',
                                                  digest, test_zip.name)
                    self.assertEqual(native.called, key == 'wtivo')
                destination = ctx.root / 'custom_nodes' / folder
                files = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
                self.assertEqual(files, set(expected))

    def test_unverified_native_payload_is_never_run(self):
        with tempfile.TemporaryDirectory() as temp:
            ctx = Context(temp, {'wtivo'})
            build = Path(temp) / 'build'
            build.mkdir()
            (build / extras._RAR).write_bytes(b'tampered')
            with patch.object(extras.subprocess, 'run') as run:
                with self.assertRaisesRegex(ValueError, 'verification'):
                    extras._install_native(ctx, Path(temp))
                run.assert_not_called()
            f = build / 'module.pyd'
            f.write_bytes(b'verified')
            with patch.object(extras, '_NATIVE', {f.name: sha256(f)}):
                self.assertTrue(extras._native_valid(build))
                f.write_bytes(b'changed')
                self.assertFalse(extras._native_valid(build))


if __name__ == '__main__':
    unittest.main()
