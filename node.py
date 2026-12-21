"""Native InvokeAI 7 tools for local single-image and turnaround workflows."""
from typing import Literal
from dataclasses import replace
from pydantic import BaseModel

from PIL import Image
from invokeai.invocation_api import (
    BaseInvocation, BaseInvocationOutput, Classification, ImageField, ImageOutput, InputField, InvocationContext,
    MetadataField, OutputField, WithBoard, WithMetadata, invocation, invocation_output,
)

from .pipeline import VERSION, Options, run
from .studio_paths import AUTHOR
from . import clay as clay_helper, gallery


class MemoryField(BaseModel):
    profile: Literal["Auto", "Low VRAM", "Balanced", "Full Quality", "Maximum Detail"] = InputField(
        default="Auto", title="GPU profile", ui_order=6,
        ui_choice_labels={"Auto": "Auto · Detect available VRAM", "Low VRAM": "Low VRAM · 6–8 GB",
                          "Balanced": "Balanced · 10–12 GB", "Full Quality": "Full Quality · 16 GB",
                          "Maximum Detail": "Maximum Detail · 24 GB+"},
        description="Auto measures free and total VRAM after offloading cached models. Profiles set the "
                    "model memory budgets. Choose the sampling method and final detail separately.")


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


class PaintFields(MemoryField):
    atlas: Literal["1024", "2048", "4096"] = InputField(default="2048", title="Texture size", ui_order=23,
        description="Base color atlas in pixels. The interactive preview uses a smaller copy.")
    texture_steps: int = InputField(default=6, ge=1, le=30, title="UltraTex steps", ui_order=24,
        description="Diffusion steps for the main cameras. The ten-view preset also runs a shorter guided pass.")
    texture_seed: int = InputField(default=0, ge=0, le=4294967295, title="Texture seed", ui_order=25)
    color_match: int = InputField(default=60, ge=0, le=100, title="Match source colors (%)", ui_order=26,
        description="Align UltraTex colors with the foreground. Zero preserves the generated colors.")
    viewer: Literal["Save", "Open", "Off"] = InputField(default="Save", title="3D viewer", ui_order=27,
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


def generate(node, context, opts, guide=None, source=None, sides=None):
    color = context.images.get_pil(node.image.image_name)
    opts = replace(opts,texture=node.texture,atlas=int(node.atlas),texture_steps=node.texture_steps,
                   texture_seed=node.texture_seed,color_match=node.color_match,viewer=node.viewer!="Off",
                   profile=node.profile)
    try:
        folder, info = run(color,guide,opts,gallery.export_root(context),source_glb=source,
                           cancel=context.util.is_canceled, report=context.util.signal_progress,
                           sides=sides, device=context.models.execution_device,
                           offload=context.models.make_room_in_vram)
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
                                gpu_profile=info["gpu"]["profile"] if info["gpu"] else "CPU",
                                warnings=info["warnings"])
    if source is None:
        metadata["studio3d"].update(shape_seed=opts.shape_seed,refine_seed=opts.refine_seed,
                                    source_mode=opts.source_mode, views=info["reference_views"],
                                    wtivo=opts.watertight, sampler=opts.sampler, topology=info.get("topology"))
    with Image.open(folder / info["preview"]) as preview:
        dto = context.images.save(image=preview.convert("RGB"), metadata=MetadataField(root=metadata))
    gallery.bind(folder,dto.image_name)
    result = [f"{opts.atlas}px texture embedded." if info["textured"] else "Clay model saved."]
    if info["gpu"]:
        result.append(f"{info['gpu']['profile']} profile.")
    if info.get("topology") and info["topology"]["watertight"]:
        result.append("WTiVo passed the closed-edge check before UV seams.")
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
    tags=["3D", "VecShape", "TRELLIS.2", "Pixal3D", "MultiView", "WTiVo", "Direct3D", "mesh", "GLB", "low VRAM", "UltraTex", "texture", "viewer"],
    version=VERSION, use_cache=False, classification=Classification.Beta,
)
class StudioMeshInvocation(BaseInvocation, WithMetadata, WithBoard, PaintFields):
    """Build a GLB, UV texture and viewer from one or four views. 3D Studio by @AdianaLoveless."""

    source_mode: Literal["VecShape", "TRELLIS.2", "Pixal3D strip", "Pixal3D grid", "Pixal3D separate"] = InputField(
        default="VecShape", title="Base mesh and views", ui_order=0,
        ui_choice_labels={"VecShape":"VecShape · Single", "TRELLIS.2":"TRELLIS.2 · Single",
                          "Pixal3D strip":"Pixal3D · Horizontal strip", "Pixal3D grid":"Pixal3D · 2 × 2 sheet",
                          "Pixal3D separate":"Pixal3D · Four separate images"},
        description="Pixal3D uses front, left, back, right in reading order for both shape and refinement.")
    image: ImageField = InputField(title="Color image or sheet", ui_order=1,
        description="Use one complete subject, a turnaround sheet, or the front image in separate mode.")
    left: ImageField | None = InputField(default=None, title="Left view", ui_order=2,
        description="Only for Pixal3D with separate images.")
    back: ImageField | None = InputField(default=None, title="Back view", ui_order=3,
        description="Only for Pixal3D with separate images.")
    right: ImageField | None = InputField(default=None, title="Right view", ui_order=4,
        description="Only for Pixal3D with separate images.")
    clay: ImageField | None = InputField(default=None, title="Clay reference (optional)", ui_order=5,
        description="Same pose and layout. For separate images this replaces the front guide only.")
    name: str = InputField(default="Sculpt", title="Asset name", max_length=64, ui_order=7,
        description="A unique run folder is created in outputs/3DStudio for every export.")
    detail: Literal["VecShape only", "512", "1024", "1536"] = InputField(
        default="1024", title="Refinement", ui_order=8,
        ui_choice_labels={"VecShape only":"Base mesh only", "512":"512 · Draft", "1024":"1024 · Standard",
                          "1536":"1536 · Fine"},
        description="Each level includes the preceding stages. 1536 matches the original Low VRAM workflow.")
    sampler: Literal["worker", "native"] = InputField(default="worker", title="Direct3D sampling", ui_order=9,
        ui_choice_labels={"worker":"Efficient · FDG", "native":"Staged · LCM + CFG"},
        description="Efficient uses FDG guidance. Staged uses discrete LCM steps and Surface Nets.")
    weights: Literal["auto", "w8g32", "bf16"] = InputField(default="auto", title="Direct3D checkpoints", ui_order=21,
        ui_choice_labels={"auto":"Auto · Prefer BF16 when available", "w8g32":"INT8 · W8G32", "bf16":"BF16 · Staged only"},
        description="Auto uses a complete BF16 set for Staged sampling on Full Quality or higher. Otherwise it uses INT8.")
    coarse_detail: Literal["Auto", "512", "1024", "1536"] = InputField(
        default="Auto", title="TRELLIS.2 / Pixal3D base grid", ui_order=10,
        description="Auto fits the base to the selected profile and output grid. VecShape always uses 512.")
    background: Literal["Auto", "Remove", "Use alpha"] = InputField(default="Auto", title="Background", ui_order=11,
        description="Auto uses existing alpha or runs BiRefNet. Use alpha requires a transparent PNG.")
    target_faces: int = InputField(default=2000000, ge=0, le=10000000, title="Target triangles", ui_order=12,
        description="Approximate upper target after cleanup. Zero disables simplification.")
    watertight: bool = InputField(default=False, title="Watertight · WTiVo", ui_order=13,
        description="Close the surface with WTiVo. Overrides Clean mesh. Low VRAM uses the CPU solver.")
    cleanup: bool = InputField(default=True, title="Clean mesh", ui_order=14,
        description="When WTiVo is off, rebuild the surface on CPU before reducing triangles.")
    save_raw: bool = InputField(default=False, title="Keep raw GLB", ui_order=15,
        description="Also export the original triangles before cleanup and simplification.")
    sharp_edges: bool = InputField(default=False, title="Sharp edges", ui_order=16,
        description="Use dual contouring for hard-surface objects during refinement.")
    shape_seed: int = InputField(default=42, ge=0, le=4294967295, title="Shape seed", ui_order=17)
    refine_seed: int = InputField(default=2026, ge=0, le=4294967295, title="Refinement seed", ui_order=18)
    shape_steps: int = InputField(default=50, ge=2, le=100, title="VecShape steps", ui_order=19)
    refine_steps: int = InputField(default=8, ge=1, le=30, title="Steps per refinement level", ui_order=20)
    texture: Literal["Off", "Reference", "UltraTex Draft", "UltraTex", "UltraTex Plus"] = InputField(
        default="Off", title="Texturing", ui_choice_labels=LABELS, ui_order=22,
        description="Reference projects the color image on CPU. UltraTex generates additional camera views.")

    def invoke(self, context: InvocationContext) -> StudioMeshOutput:
        guide = context.images.get_pil(self.clay.image_name) if self.clay and self.detail != "VecShape only" else None
        sides = None
        if self.source_mode == "Pixal3D separate":
            if not (self.left and self.back and self.right):
                raise ValueError("For four separate images, fill the front, left, back and right views.")
            sides = [context.images.get_pil(field.image_name) for field in (self.left, self.back, self.right)]
        opts = Options(resolution=0 if self.detail == "VecShape only" else int(self.detail),
                       source_mode=self.source_mode, watertight=self.watertight, sampler=self.sampler, weights=self.weights,
                       coarse_resolution=0 if self.coarse_detail=="Auto" else int(self.coarse_detail),
                       name=self.name, shape_seed=self.shape_seed, refine_seed=self.refine_seed,
                       shape_steps=self.shape_steps, refine_steps=self.refine_steps, target_faces=self.target_faces,
                       cleanup=self.cleanup, save_raw=self.save_raw, sharp_edges=self.sharp_edges, background=self.background)
        return generate(self,context,opts,guide,sides=sides)


@invocation(
    "studio3d_clay", title="3D Studio · Grey Clay Image", category="3D Studio",
    tags=["3D", "clay", "image", "Qwen", "reference", "relief"], version=VERSION,
    use_cache=False, classification=Classification.Beta,
)
class StudioClayInvocation(BaseInvocation, WithMetadata, WithBoard, MemoryField):
    """Make a same-view grey reference to guide Direct3D refinement. 3D Studio by @AdianaLoveless."""
    image: ImageField = InputField(title="Color image", ui_order=0)
    method: Literal["Auto", "CPU relief", "Qwen Image 2.1"] = InputField(
        default="Auto", title="Clay method", ui_order=1,
        description="Auto uses Qwen when its three models are installed and the profile is Balanced or higher. "
                    "CPU relief preserves existing edges, including markings and shadows.")
    size: Literal["512", "1024", "1536"] = InputField(default="1536", title="Reference size", ui_order=2)
    strength: int = InputField(default=60, title="CPU relief strength", ge=0, le=100, ui_order=3)
    seed: int = InputField(default=56, ge=0, le=4294967295, title="Qwen seed", ui_order=4)
    steps: int = InputField(default=25, ge=1, le=50, title="Qwen steps", ui_order=5)

    def invoke(self, context: InvocationContext) -> ImageOutput:
        try:
            image, details = clay_helper.make(
                context.images.get_pil(self.image.image_name), method=self.method, strength=self.strength,
                size=int(self.size), seed=self.seed, steps=self.steps, profile=self.profile,
                output=gallery.export_root(context), report=context.util.signal_progress, cancel=context.util.is_canceled,
                device=context.models.execution_device, offload=context.models.make_room_in_vram)
        except InterruptedError:
            from invokeai.app.services.session_processor.session_processor_common import CanceledException
            raise CanceledException() from None
        metadata = dict(self.metadata.root) if self.metadata else {}
        metadata["studio3d_clay"] = dict(studio_author=AUTHOR, studio_version=VERSION, **details)
        context.logger.info("3D Studio created a clay reference with " + details["method"])
        return ImageOutput.build(context.images.save(image=image, metadata=MetadataField(root=metadata)))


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
