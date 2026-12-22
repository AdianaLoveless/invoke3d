"""Standalone installer safeguards. No network, GPU or real Invoke configuration."""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch, Mock
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'installer'))
import setup, library, io_support, studio_paths, deploy


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name).resolve()
        self.home = self.path / '3D library'
        self.config = self.path / 'studio.json'
        self.args = ['--home', str(self.home), '--config', str(self.config)]
        self.ctx = io_support.Context(self.home, {'vecshape'}, log=lambda _: None)
        self.data = b'model test data'
        self.model = dict(path='models/Direct3D/image_encoder/model.safetensors',
                          sha256=hashlib.sha256(self.data).hexdigest(), size=len(self.data),
                          url=None, source='https://example.org/weights')

    def test_unconfigured_plan_and_blocked_install(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(setup.main(self.args+['--plan', '--profile', 'full']), 0)
            if sys.platform == 'win32' and sys.version_info[:2] == (3,12):
                with self.assertRaisesRegex(RuntimeError, 'encoder files missing'):
                    setup.main(self.args+['--install', '--yes', '--profile', 'geometry'])
        self.assertIn('Meta access', output.getvalue())
        self.assertFalse(self.home.exists())
        self.assertFalse(self.config.exists())

    def test_directory_ownership_and_interpreter(self):
        self.home.mkdir()
        foreign = self.home / 'existing-install'
        foreign.write_text('unrelated')
        with self.assertRaises(ValueError):
            library.validate_home(self.home)
        self.assertEqual(studio_paths.primary_python(self.ctx.root), self.home / 'python_embeded/python.exe')
        (self.home/studio_paths.MARKER).write_text(library.ID)
        self.assertEqual(studio_paths.primary_python(self.ctx.root), self.home / 'runtime/Scripts/python.exe')
        with self.assertRaises(ValueError):
            library.validate_home(ROOT / 'models')

    def test_import_only_verified_data_and_preserve_settings(self):
        self.config.write_text('old')
        source = self.home/'import'/'model.safetensors'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'x'*len(self.data))
        rows, missing, _ = library.plan(self.ctx, [self.model], [])
        self.assertFalse(missing)
        dest = rows[0][1]
        with self.assertRaises(ValueError):
            library.acquire(self.ctx, rows)
        self.assertFalse(dest.exists())
        self.assertEqual(self.config.read_text(), 'old')
        source.write_bytes(self.data)
        library.acquire(self.ctx, rows)
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertFalse(source.samefile(dest))
        library.activate(self.ctx, self.config)
        self.assertEqual(next(self.path.glob('studio.json.*.bak')).read_text(), 'old')
        self.assertEqual(json.loads(self.config.read_text())['asset_root'], str(self.ctx.root))

    def test_path_and_archive_guards(self):
        for name in ['../outside', 'D:/x', '/absolute', 'x:stream', 'NUL.txt', 'x/..\\escape']:
            with self.assertRaises(ValueError):
                io_support.relative(name)
        file = self.path/'test.zip'
        with zipfile.ZipFile(file, 'w') as z:
            z.writestr('adapter/../outside', self.data)
        with self.assertRaises(ValueError):
            self.ctx.extract(file, self.ctx.root, prefix='adapter')
        self.assertFalse((self.home/'outside').exists())

    def test_range_and_wrong_digest(self):
        target = self.path/'model'
        partial = self.path/'model.part'
        partial.write_bytes(self.data[:4])
        response = io.BytesIO(self.data[4:])
        response.status, response.headers = 206, {'Content-Range': 'bytes 4-14/15'}
        client = Mock()
        client.open.return_value = response
        with patch('urllib.request.build_opener', return_value=client):
            io_support.download(self.model['source'], self.model['sha256'], target, self.ctx.log, len(self.data))
            self.assertEqual(client.open.call_args.args[0].headers['Range'], 'bytes=4-')
            self.assertEqual(target.read_bytes(), self.data)
            response = io.BytesIO(b'bad')
            response.status, response.headers = 200, {}
            client.open.return_value = response
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                io_support.download(self.model['source'], '0'*64, target, self.ctx.log)
            self.assertEqual(target.read_bytes(), self.data)
            self.assertFalse(partial.exists())

    @unittest.skipUnless(sys.platform == 'win32' and sys.version_info[:2] == (3,12), 'Windows setup')
    def test_failed_worker_check_does_not_activate(self):
        self.config.write_text('old')
        with patch.object(setup.extras,'install'), patch.object(setup.runtimes,'provision'), \
            patch.object(setup,'space',return_value=True), redirect_stdout(io.StringIO()), \
            patch.object(setup.runtimes,'smoke',side_effect=RuntimeError("broken worker")):
            with self.assertRaisesRegex(RuntimeError, "broken worker"):
                setup.main(self.args+['--install','--yes'])
        self.assertEqual(self.config.read_text(), 'old')
        self.assertFalse(list(self.path.glob('*.bak')))

    def test_private_hub_verification_and_fallback(self):
        exe = self.home/'runtime/Scripts/python.exe'
        exe.parent.mkdir(parents=True)
        exe.touch()
        item = dict(self.model, size=2**27, url='https://huggingface.co/org/repo/resolve/rev/sub/file')
        dest = self.ctx.root/item['path']

        def fake(command, cwd, env):
            self.assertEqual(command[-3:], ['org/repo', 'sub/file', 'rev'])
            self.assertNotIn('HF_TOKEN', env)
            self.assertEqual(env['HF_HOME'], cwd)
            src = Path(cwd)/'data/sub/file'
            src.parent.mkdir(parents=True)
            src.write_bytes(self.data)
            return Mock(returncode=0)

        with patch.dict(library.os.environ, HF_TOKEN='private'), patch.object(library.subprocess, 'run', fake):
            with self.assertRaises(ValueError):
                library.fetch_public(self.ctx, item, dest)
            self.assertFalse(dest.exists())
            with patch.object(library, 'verify') as verify:
                library.fetch_public(self.ctx, item, dest)
                verify.assert_called_once()
            self.assertEqual(dest.read_bytes(), self.data)
            dest.unlink()
        with patch.object(library.subprocess, 'run', return_value=Mock(returncode=1)), \
                patch.object(library, 'download') as retry:
            library.fetch_public(self.ctx, item, dest)
            retry.assert_called_once()

    def test_resumed_model_skips_hub_and_counts_remaining_bytes(self):
        item = dict(self.model, size=2**27, url='https://huggingface.co/org/repo/resolve/rev/file')
        partial = self.ctx.root/(item['path'] + '.part')
        partial.parent.mkdir(parents=True)
        partial.write_bytes(self.data)
        rows, missing, size = library.plan(self.ctx, [item], [])
        self.assertFalse(missing)
        self.assertEqual(size, item['size'] - len(self.data))
        with patch.object(library.subprocess, 'run') as hub, patch.object(library, 'download') as retry:
            library.acquire(self.ctx, rows)
            hub.assert_not_called()
            retry.assert_called_once()

    def test_presets_match_profile_capabilities(self):
        for profile, title in setup.START.items():
            wf = json.loads((ROOT/'workflows'/f'3D Studio - {title}.json').read_text('utf-8'))
            args = wf['nodes'][0]['data']['inputs']
            caps = setup.PROFILES[profile]
            if 'direct' not in caps:
                self.assertEqual(args['detail']['value'], 'VecShape only')
            if 'ultratex' not in caps:
                self.assertEqual(args['texture']['value'], 'Reference')
            if 'wtivo' not in caps:
                self.assertFalse(args['watertight']['value'])

    def test_deploy_checks_integrity_and_refuses_overwrite(self):
        pack, app = self.path / 'pack', self.path / 'test app'
        app.mkdir()
        (app/'invokeai.yaml').touch()
        (pack/'installer').mkdir(parents=True)
        entries = ('__init__.py', 'Install.cmd', 'installer/setup.py', 'node.py')
        for name in entries:
            (pack/name).write_bytes(self.data)
        (pack/deploy.MANIFEST).write_text(json.dumps({n: self.model['sha256'] for n in entries}))
        dest = deploy.destination(pack, app)
        (pack/'node.py').write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            deploy.install(pack, dest)
        self.assertFalse(dest.exists())
        (pack/'node.py').write_bytes(self.data)
        (pack/'private.json').touch()
        deploy.install(pack, dest)
        self.assertFalse((dest/'private.json').exists())
        with self.assertRaises(FileExistsError):
            deploy.destination(pack, app)
        self.assertIsNone(deploy.destination(dest, app))


if __name__ == '__main__':
    unittest.main()
