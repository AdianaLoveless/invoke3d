"""Rebuild the local Invoke workflow templates. No external installation required."""
from pathlib import Path
import json
import sys
from uuid import uuid5, NAMESPACE_URL

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio_paths import AUTHOR, VERSION

BASE = "https://github.com/" + AUTHOR
FIELDS = {
    "image": ("Color image or sheet", None, ""),
    "clay": ("Clay reference (optional)", None, "Use the same pose and framing, or leave empty."),
    "left": ("Left view", None, ""),
    "back": ("Back view", None, ""),
    "right": ("Right view", None, ""),
    "source_mode": ("Base mesh and views", "VecShape", ""),
    "profile": ("GPU profile", "Auto", "Auto checks total and free memory after Invoke releases cached models."),
    "name": ("Asset name", "Sculpt", ""),
    "detail": ("Refinement", "1024", "Each grid includes the smaller stages. Base mesh only skips Direct3D."),
    "weights": ("Direct3D checkpoints", "auto", "Auto uses a complete BF16 set for Staged sampling on Full Quality or higher. Otherwise it uses INT8."),
    "sampler": ("Direct3D sampling", "worker", "Use Staged at 15 steps or Efficient at 8. For the Max detail route use Efficient with 20 steps and keep the raw GLB."),
    "coarse_detail": ("TRELLIS.2 / Pixal3D base grid", "Auto", "Auto fits the starting grid to available VRAM. VecShape stays at 512."),
    "background": ("Background", "Auto", "Auto keeps existing transparency or separates the subject with BiRefNet."),
    "target_faces": ("Target triangles", 2_000_000, "Approximate limit after cleanup. Set zero to keep all triangles."),
    "watertight": ("Watertight · WTiVo", False, "Use WTiVo instead of Clean mesh. Low VRAM uses the CPU solver."),
    "cleanup": ("Clean mesh", True, "Reconstruct the surface on CPU when WTiVo is off."),
    "save_raw": ("Keep raw GLB", False, "Save the dense unpainted geometry before repair and reduction."),
    "sharp_edges": ("Sharp edges", False, "Use dual contouring during refinement."),
    "shape_seed": ("Shape seed", 42, ""),
    "refine_seed": ("Refinement seed", 2026, ""),
    "shape_steps": ("VecShape steps", 50, "Only applies to VecShape."),
    "refine_steps": ("Steps per refinement level", 8, ""),
    "texture": ("Texturing", "Off", "Reference uses CPU projection. UltraTex generates extra camera views for base color."),
    "atlas": ("Texture size", "2048", ""),
    "viewer": ("3D viewer", "Save", "Save writes Viewer.html. Open also launches the viewer on this PC."),
    "texture_steps": ("UltraTex steps", 6, ""),
    "texture_seed": ("Texture seed", 0, ""),
    "color_match": ("Match source colors (%)", 60, "Set zero to keep the generated palette."),
    "source_preview": ("Original 3D Studio preview", None, "Select the three-view render from the Invoke gallery."),
    "method": ("Clay method", "Auto", "Auto uses local Qwen Image 2.1 on Balanced or higher if installed. Otherwise it uses CPU relief."),
    "size": ("Reference size", "1536", ""),
    "strength": ("CPU relief strength", 60, "Set zero for plain greyscale. Painted markings and shadows may remain."),
    "steps": ("Qwen steps", 25, ""),
    "seed": ("Qwen seed", 56, ""),
}
GEN = [
    ("Starter", "One complete subject. VecShape builds the base mesh. Reference painting projects the original colors. Leave refinement and watertight cleanup off for Starter.",
     dict(detail="VecShape only", texture="Reference")),
    ("Direct3D", "One complete subject. Refine VecShape at 1024 with Direct3D, then project the original colors. Leave watertight cleanup off for the Direct3D profile.",
     dict(detail="1024", texture="Reference")),
    ("Low VRAM", "Start with one complete subject. The low-memory preset uses VecShape, 1024 refinement and six texture views.",
     dict(profile="Low VRAM", texture="UltraTex")),
    ("Full Quality", "Start with one subject. TRELLIS.2 builds the shape. Staged refinement, WTiVo and the raw export are enabled.",
     dict(source_mode="TRELLIS.2", detail="1536", sampler="native", refine_steps=15, watertight=True, save_raw=True)),
    ("Pixal3D MultiView", "Use a four-view turnaround. Pixal3D and Direct3D both use all four views to model the subject.",
     dict(source_mode="Pixal3D strip", detail="1536", watertight=True)),
    ("Watertight + Texture", "Use one subject. WTiVo closes the surface, then UltraTex paints a UV base-color map from ten cameras.",
     dict(watertight=True, detail="1536", texture="UltraTex Plus", target_faces=500_000, texture_steps=25)),
    ("Native Single or MultiView", "Choose TRELLIS.2 for one subject or Pixal3D for a turnaround. Both use staged Direct3D sampling and CPU cleanup.",
     dict(source_mode="TRELLIS.2", detail="1536", sampler="native", refine_steps=15)),
]
RESULT = "Find the GLB and any saved viewer in outputs/3DStudio. Keep the original gallery preview to repaint or reopen it."
ORDER = "For Pixal3D, use front, left, back, right. Read sheets left to right, then top to bottom. For separate images, put the front in the color field."
SIDE = ("Separate images only", ORDER, ["left", "back", "right"])


def template(name, kind, label, description, sections, values, tags):
    identity = str(uuid5(NAMESPACE_URL, BASE + "/invoke3d/workflows/" + name))
    root = "container-studio3d"
    elements = {root: dict(id=root, type="container", data=dict(layout="column", children=[]))}
    def add(key, kind, **data):
        elements[key] = dict(id=key, type=kind, parentId=root)
        if data:
            elements[key]["data"] = data
        elements[root]["data"]["children"].append(key)
    inputs = {}
    for index, (title, intro, fields) in enumerate(sections):
        if index:
            add(f"divider-{index}", "divider")
        add(f"heading-{index}", "heading", content=title)
        if intro:
            add(f"text-{index}", "text", content=intro)
        for field in fields:
            title, default, hint = FIELDS[field]
            if field == "image" and kind != "image_to_mesh":
                title = "Color image"
            value = values.get(field, default)
            assert field not in inputs
            inputs[field] = dict(name=field, label=title, description=hint)
            if value is not None:
                inputs[field]["value"] = value
            settings = {}
            if type(value) == int:
                settings["settings"] = dict(type="integer-field-config", component="number-input", showShuffle=False)
            add("node-field-"+field, "node-field", fieldIdentifier=dict(nodeId=identity, fieldName=field),
                showDescription=bool(hint), **settings)
    if kind != "viewer":
        inputs["board"] = dict(name="board", label="", description="", value="auto")
        inputs["metadata"] = dict(name="metadata", label="", description="")
    assert set(values) <= set(inputs)
    credit = "3D Studio for Invoke by @" + AUTHOR
    node = dict(id=identity, type="invocation", position=dict(x=240, y=60),
                data=dict(id=identity, type="studio3d_"+kind, version=VERSION, nodePack="invoke3d",
                          label="3D Studio · "+label, notes=credit, inputs=inputs, isOpen=kind!="image_to_mesh",
                          isIntermediate=False, useCache=False))
    return dict(name="3D Studio · "+name, author=AUTHOR, version=VERSION, contact=BASE,
                description=description, tags="3D, " + tags, notes=credit + ". Runs locally in Invoke with private workers.",
                exposedFields=[], meta=dict(category="user", version="3.0.0"),
                form=dict(elements=elements, rootElementId=root), nodes=[node], edges=[])


def build():
    for name, intro, values in GEN:
        multi = "MultiView" in name
        sections = [("References", intro + (" " + ORDER if multi else ""), ["source_mode", "image", "profile"])]
        sections.extend([
            ("Mesh", "", ["name", "detail", "watertight", "target_faces"]),
            ("Color and viewer", RESULT, ["texture", "atlas", "viewer"]),
            ("Refinement and cleanup", "", ["clay", "background", "sampler", "refine_steps", "weights", "coarse_detail",
                                             "cleanup", "save_raw", "sharp_edges"]),
            ("Seeds and sampling", "", ["shape_seed", "refine_seed", "shape_steps",
                                        "texture_steps", "texture_seed", "color_match"]),
        ])
        sections.append(SIDE)
        yield name, template(name, "image_to_mesh", "Image to GLB", intro, sections, values,
                             "Direct3D, VecShape, TRELLIS.2, Pixal3D, UltraTex, WTiVo, GLB, " + name)
    intro = "Make a same-angle reference. In a mesh workflow, select the original as Color and this result as Clay reference."
    yield "Grey Clay Image", template("Grey Clay Image", "clay", "Grey Clay Image", intro,
              [("Reference", intro, ["image", "method", "size"]), ("CPU relief", "", ["strength"]),
               ("Qwen Image 2.1", "These settings apply to the optional local model.", ["profile", "steps", "seed"])],
              {}, "clay, relief, Qwen, Direct3D")
    intro = "Choose the original preview and a new reference from the front. This creates a separate export."
    yield "Retexture", template("Retexture", "repaint", "Retexture a Model", intro,
              [("Saved model", intro, ["source_preview", "image", "name"]),
               ("Paint", RESULT, ["texture", "atlas", "viewer"]),
               ("Settings", "", ["background", "profile", "texture_steps", "texture_seed", "color_match"])],
              dict(name="Repaint", texture="UltraTex"), "UltraTex, texture, viewer, GLB")
    intro = "Open the interactive model on the local Invoke PC. The original export folder must still exist."
    yield "Open Viewer", template("Open Viewer", "viewer", "Open 3D Viewer", intro,
              [("Saved model", intro, ["source_preview"])], {}, "viewer, GLB")


if __name__ == "__main__":
    for name, workflow in build():
        path = ROOT/"workflows"/f"3D Studio - {name}.json"
        path.write_text(json.dumps(workflow, indent=2, ensure_ascii=False)+"\n", encoding="utf-8", newline="\n")
        print(path.name)
