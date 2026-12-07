"""Asset manager entry point (path named by the geometry-scaling spec).

The implementation lives in orchestrator/asset_pipeline/manager.py: assets tagged "foliage" or
"background_prop" are baked once into BC7/KTX2 octahedral impostors under assets/library/impostors/,
and "hero" meshes get a meshlet LOD cache under assets/library/meshes/.
"""
from .asset_pipeline.manager import AssetManager  # noqa: F401

__all__ = ["AssetManager"]
