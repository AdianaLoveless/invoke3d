"""Install and remove a local Git clone in a fresh, isolated Invoke 7.0.1 library.
Use the Invoke virtual environment. No network listener, external repository or GPU job.
"""
import json
import os
import stat
from pathlib import Path
import sys
import tempfile

import httpx

source = Path(__file__).resolve().parents[1]
if source.name != "invoke3d" or not (source / ".git").exists():
    raise SystemExit("Run from a local Git clone named invoke3d with a committed working tree.")
sandbox = Path(tempfile.mkdtemp(prefix="invoke3d-test-")).resolve()
print("Disposable test folder",sandbox)
(sandbox/"invokeai.yaml").write_text("schema_version: 4.0.3\nmultiuser: false\nscan_models_on_startup: false\n")
os.environ.update(INVOKEAI_ROOT=str(sandbox), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", INVOKE3D_CONFIG=str(sandbox/"no-settings.json"),
                  CUDA_VISIBLE_DEVICES="-1")
sys.argv=["invokeai-web","--root",str(sandbox)]
from invokeai.frontend.cli.arg_parser import InvokeAIArgs
InvokeAIArgs.parse_args()
from invokeai.app.services.config.config_default import get_config
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.app.run_app import apply_server_runtime, get_app
config=get_config()
if (config.root_path.resolve()!=sandbox or config.db_url or not config.db_path.resolve().is_relative_to(sandbox)
        or not config.outputs_path.resolve().is_relative_to(sandbox)
        or config.custom_nodes_path.resolve()!=sandbox/"nodes"):
    raise RuntimeError("Unsafe test root. No installation attempted.")
logger=InvokeAILogger.get_logger(config=config)
apply_server_runtime(config,logger)
app,loop=get_app()


def result(response):
    response.raise_for_status()
    data=response.json()
    assert data.get("success", True), data
    return data


async def verify():
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        route="/api/v2/custom_nodes"
        target=sandbox/"nodes/invoke3d"
        assert not target.exists()
        response=result(await client.post(route+"/install",json={"source":source.as_uri()}))
        print("Installation",response)
        assert response["workflows_imported"]==8 and response["name"]=="invoke3d"
        items=result(await client.get(route+"/"))["node_packs"]
        pack=next(n for n in items if n["name"]=="invoke3d")
        assert set(pack["node_types"])=={"studio3d_clay","studio3d_repaint","studio3d_viewer","studio3d_image_to_mesh"}
        print("Node types",pack["node_types"])
        ids=json.loads((target/".invokeai_pack_manifest.json").read_text())["workflow_ids"]
        assert len(set(ids))==8
        for wid in ids:
            saved=result(await client.get("/api/v1/workflows/i/"+wid))
            workflow=saved.get("workflow",saved)
            assert workflow["author"]=="AdianaLoveless" and workflow["version"]=="1.2.0",workflow.keys()
            print("Workflow",workflow["name"],workflow["author"])
        if target.resolve()!=sandbox/"nodes/invoke3d" or not (target/".git").is_dir():
            raise RuntimeError("Expected disposable local Git clone.")
        # Invoke 7.0.1 delegates to rmtree without an onexc handler. Windows
        # refuses to unlink Git's read-only clone files. Touch ONLY test copies.
        if os.name == "nt":
            folder=target/".git/objects/pack"
            if folder.resolve()!=folder:
                raise RuntimeError("Unexpected linked directory in the disposable clone")
            for item in folder.glob("pack-*"):
                if item.suffix not in {".idx",".pack",".rev"}:
                    continue
                if item.resolve()!=item or item.stat().st_nlink!=1:
                    raise RuntimeError("Test Git files must not be linked")
                if not item.stat().st_mode & stat.S_IWRITE:
                    print("Windows workaround for disposable Git file",item.suffix)
                    item.chmod(stat.S_IREAD | stat.S_IWRITE)
        removed=result(await client.delete(route+"/invoke3d"))
        assert not target.exists() and not result(await client.get(route+"/"))["node_packs"]
        for wid in ids:
            assert (await client.get("/api/v1/workflows/i/"+wid)).status_code==404
        print("Removal",removed)
        print("PASS local install, eight credited workflows, four node types and uninstall")


loop.run_until_complete(verify())
