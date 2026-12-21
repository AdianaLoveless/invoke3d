"""Invoke 3D Studio. Import only the lightweight Invoke registration at startup."""
from .node import StudioMeshInvocation, StudioMeshOutput, StudioRepaintInvocation, StudioViewerInvocation

__all__ = ["StudioMeshInvocation", "StudioMeshOutput", "StudioRepaintInvocation", "StudioViewerInvocation"]
