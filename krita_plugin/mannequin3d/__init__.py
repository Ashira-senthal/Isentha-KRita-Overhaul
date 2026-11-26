"""Krita entry point for the Krita Overhaul 3D mannequin docker."""

from krita import DockWidgetFactory, DockWidgetFactoryBase, Krita

from .docker import Mannequin3DDocker

DOCKER_ID = "Mannequin3DDocker"
AREA = DockWidgetFactoryBase.DockPosition.DockRight


def register(instance=None):
    """Register the docker. Krita calls this when the plugin is enabled."""
    instance = instance or Krita.instance()
    instance.addDockWidgetFactory(DockWidgetFactory(DOCKER_ID, AREA, Mannequin3DDocker))
    print("[krita-overhaul] docker registered: Settings > Dockers > 3D Mannequin")
    return True


register()
