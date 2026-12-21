"""Native InvokeAI 7 node for local, low-memory image-to-mesh jobs."""
from typing import Literal
from dataclasses import replace
from pydantic import BaseModel

from PIL import Image
from invokeai.invocation_api import (
    BaseInvocation, BaseInvocationOutput, Classification, ImageField, InputField, InvocationContext,
    MetadataField, OutputField, WithBoard, WithMetadata, invocation, invocation_output,
)

from .pipeline import VERSION, Options, run
from .studio_paths import AUTHOR
from . import gallery


@invocation_output("studio3d_mesh_output")
class StudioMeshOutput(BaseInvocationOutput):
    """A rendered image for the gallery and the local GLB location."""

    image: ImageField = OutputField(title="Preview", description="Rendered views of the exported geometry.")
    width: int = OutputField(description="Preview width in pixels.")
    height: int = OutputField(description="Preview height in pixels.")
    glb_path: str = OutputField(title="GLB path", description="Full local path to the exported mesh.")
    triangles: int = OutputField(title="Triangles", description="Final triangle count.")
    viewer_path: str = OutputField(title="3D viewer", description="Double-click this offline HTML file to orbit the model.")
    texture_path: str = OutputField(title="Base color", description="The full-resolution embedded base color, also saved as a PNG.")
    status: str = OutputField(title="Status", description="Texture and interactive preview result.")


class PaintFields(BaseModel):
    atlas: Literal["1024", "2048", "4096"] = InputField(default="2048", title="Texture size", ui_order=14,
        description="Base color atlas in pixels. The interactive preview uses a smaller copy.")
    texture_steps: int = InputField(default=6, ge=1, le=30, title="UltraTex steps", ui_order=15,
        description="Diffusion steps for the main cameras. The ten-view preset also runs a shorter guided pass.")
    texture_seed: int = InputField(default=0, ge=0, le=4294967295, title="Texture seed", ui_order=16)
    color_match: int = InputField(default=60, ge=0, le=100, title="Match source colors (%)", ui_order=17,
        description="Align UltraTex colors with the foreground. Zero preserves the generated colors.")
    viewer: Literal["Save", "Open", "Off"] = InputField(default="Save", title="3D viewer", ui_order=18,
        ui_choice_labels={"Save":"Save Viewer.html", "Open":"Open on this PC", "Off":"Off"},
        description="Open launches the offline preview in a separate browser tab on the local Invoke PC. Local admin only.")


LABELS = {"Off":"Off · Clay", "Reference":"Reference · CPU", "UltraTex Draft":"UltraTex · Quick · 512",
          "UltraTex":"UltraTex · 6 views · 1024", "UltraTex Plus":"UltraTex · 10 views · 1024"}


def completed(folder, info, dto, status):
    def local(key):
        return str(folder / info[key]) if info.get(key) else ""
    return StudioMeshOutput(image=ImageField(image_name=dto.image_name), width=dto.width, height=dto.height,
                            glb_path=local("model"), triangles=info["triangles"], viewer_path=local("viewer"),
                            texture_path=local("base_color"), status=status)


def generate(node, context, opts, guide=None, source=None):
    color = context.images.get_pil(node.image.image_name)
    opts = replace(opts,texture=node.texture,atlas=int(node.atlas),texture_steps=node.texture_steps,
                   texture_seed=node.texture_seed,color_match=node.color_match,viewer=node.viewer!="Off")
    try:
        folder, info = run(color,guide,opts,gallery.export_root(context),source_glb=source,
                           cancel=context.util.is_canceled, report=context.util.signal_progress,
                           offload=lambda: context.models.make_room_in_vram(6 * 2**30))
    except InterruptedError:
        from invokeai.app.services.session_processor.session_processor_common import CanceledException
        raise CanceledException() from None
    path = folder / info["model"]
    context.logger.info(f"3D Studio saved {info['triangles']:,} triangles to {path}")
    metadata = dict(node.metadata.root) if node.metadata else {}
    metadata["studio3d"] = dict(studio_author=AUTHOR, studio_version=VERSION,
                                asset=f"{folder.name}/{path.name}",triangles=info["triangles"],
                                texture=opts.texture if info["textured"] else "Off",
                                detail=getattr(node,"detail","Repaint"),texture_seed=opts.texture_seed,
                                warnings=info["warnings"])
    if source is None:
        metadata["studio3d"].update(shape_seed=opts.shape_seed,refine_seed=opts.refine_seed)
    with Image.open(folder / info["preview"]) as preview:
        dto = context.images.save(image=preview.convert("RGB"), metadata=MetadataField(root=metadata))
    gallery.bind(folder,dto.image_name)
    result = [f"{opts.atlas}px texture embedded." if info["textured"] else "Clay model saved."]
    if node.viewer=="Open":
        result.append(gallery.launch(context, folder / info["viewer"]))
    elif info["viewer"]:
        result.append("Open Viewer.html to rotate the model.")
    for warning in info["warnings"]:
        result.append(warning)
        context.logger.warning(warning)
    return completed(folder,info,dto," ".join(result))


@invocation(
    "studio3d_image_to_mesh", title="3D Studio · Image to GLB", category="3D Studio",
    tags=["3D", "VecShape", "Direct3D", "mesh", "GLB", "low VRAM", "UltraTex", "texture", "viewer"],
    version=VERSION, use_cache=False, classification=Classification.Beta,
)
class StudioMeshInvocation(BaseInvocation, WithMetadata, WithBoard, PaintFields):
    """Create a GLB, UV texture and viewer from one reference. 3D Studio by @AdianaLoveless."""

    image: ImageField = InputField(title="Color image", ui_order=0,
        description="One complete subject. An existing transparent background is preserved in Auto mode.")
    clay: ImageField | None = InputField(default=None, title="Clay reference (optional)", ui_order=1,
        description="Same subject and camera angle. Leave empty to refine from the color image.")
    name: str = InputField(default="Sculpt", title="Asset name", max_length=64, ui_order=2,
        description="A unique run folder is created in outputs/3DStudio for every export.")
    detail: Literal["VecShape only", "512", "1024", "1536"] = InputField(
        default="1024", title="Refinement", ui_order=3,
        ui_choice_labels={"VecShape only":"Base mesh only", "512":"512 · Draft", "1024":"1024 · Standard",
                          "1536":"1536 · Fine"},
        description="Each level includes the preceding stages. 1536 matches the original Low VRAM workflow.")
    background: Literal["Auto", "Remove", "Use alpha"] = InputField(default="Auto", ui_order=4,
        description="Auto uses existing alpha or runs BiRefNet. Use alpha requires a transparent PNG.")
    target_faces: int = InputField(default=2000000, ge=0, le=10000000, title="Target triangles", ui_order=5,
        description="Approximate upper target after cleanup. Zero disables simplification.")
    cleanup: bool = InputField(default=True, title="Clean mesh", ui_order=6,
        description="Rebuild the surface on CPU before reducing triangles.")
    save_raw: bool = InputField(default=False, title="Keep raw GLB", ui_order=7,
        description="Also export the original triangles before cleanup and simplification.")
    sharp_edges: bool = InputField(default=False, title="Sharp edges", ui_order=8,
        description="Use dual contouring for hard-surface objects during refinement.")
    shape_seed: int = InputField(default=42, ge=0, le=4294967295, title="Shape seed", ui_order=9)
    refine_seed: int = InputField(default=2026, ge=0, le=4294967295, title="Refinement seed", ui_order=10)
    shape_steps: int = InputField(default=50, ge=2, le=100, title="Shape steps", ui_order=11)
    refine_steps: int = InputField(default=8, ge=1, le=30, title="Steps per refinement level", ui_order=12)
    texture: Literal["Off", "Reference", "UltraTex Draft", "UltraTex", "UltraTex Plus"] = InputField(
        default="Off", title="Texturing", ui_choice_labels=LABELS, ui_order=13,
        description="Reference projects the color image on CPU. UltraTex generates additional camera views.")

    def invoke(self, context: InvocationContext) -> StudioMeshOutput:
        guide = context.images.get_pil(self.clay.image_name) if self.clay and self.detail != "VecShape only" else None
        opts = Options(resolution=0 if self.detail == "VecShape only" else int(self.detail),
                       name=self.name, shape_seed=self.shape_seed, refine_seed=self.refine_seed,
                       shape_steps=self.shape_steps, refine_steps=self.refine_steps, target_faces=self.target_faces,
                       cleanup=self.cleanup, save_raw=self.save_raw, sharp_edges=self.sharp_edges, background=self.background)
        return generate(self,context,opts,guide)


@invocation(
    "studio3d_repaint", title="3D Studio · Retexture a Model", category="3D Studio",
    tags=["3D","UltraTex","mesh","GLB","paint","texture"], version=VERSION,
    use_cache=False, classification=Classification.Beta,
)
class StudioRepaintInvocation(BaseInvocation, WithMetadata, WithBoard, PaintFields):
    """Repaint a saved Studio model in a new folder. 3D Studio by @AdianaLoveless."""
    source_preview: ImageField = InputField(title="Saved model preview",ui_order=0,
        description="Select a 3D Studio three-view render from the gallery. Its GLB must still be on disk.")
    image: ImageField = InputField(title="Color image",ui_order=1,
        description="Choose a reference of the subject from the original camera angle.")
    name: str = InputField(default="Repaint", title="Asset name", max_length=64, ui_order=2)
    background: Literal["Auto", "Remove", "Use alpha"] = InputField(default="Auto", ui_order=3)
    texture: Literal["Reference", "UltraTex Draft", "UltraTex", "UltraTex Plus"] = InputField(
        default="UltraTex", title="Texturing", ui_order=4,ui_choice_labels={k:v for k,v in LABELS.items() if k!="Off"})

    def invoke(self, context: InvocationContext) -> StudioMeshOutput:
        source, info, _, _ = gallery.resolve(context,self.source_preview)
        opts = Options(name=self.name,background=self.background,resolution=info["options"]["resolution"],
                       target_faces=info["triangles"],cleanup=False)
        return generate(self,context,opts,source=source)


@invocation(
    "studio3d_viewer", title="3D Studio · Open 3D Viewer", category="3D Studio",
    tags=["3D","viewer","inspect","GLB"],version=VERSION,use_cache=False,classification=Classification.Beta,
)
class StudioViewerInvocation(BaseInvocation):
    """Open a saved model on the Invoke PC as a local admin. 3D Studio by @AdianaLoveless."""
    source_preview: ImageField = InputField(title="Saved model preview",
        description="Choose the original 3D Studio three-view gallery item. No model inference runs.")

    def invoke(self, context: InvocationContext) -> StudioMeshOutput:
        path, info, dto, saved = gallery.resolve(context,self.source_preview)
        try:
            viewer=gallery.ensure_viewer(context,path,info,dto,saved)
        except InterruptedError:
            from invokeai.app.services.session_processor.session_processor_common import CanceledException
            raise CanceledException() from None
        info["viewer"]=viewer.name
        return completed(path.parent, info, dto, gallery.launch(context,viewer))
