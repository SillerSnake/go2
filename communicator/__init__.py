# communicator/__init__.py
import os
import sys
import logging

logger = logging.getLogger(__name__)

def setup_import_paths():
    # Get the root of the project based on this file's directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    idl_path = os.path.join(project_root, 'communicator', 'idl')
    if idl_path not in sys.path:
        sys.path.insert(0, idl_path)
        logger.debug("Added %s to sys.path", idl_path)


def setup_cyclonedds_library():
    """Windows: use the Cyclone DDS native library shipped in vendor/cyclonedds, so nothing has to be
    installed or configured by hand. A CYCLONEDDS_HOME that is already set is left alone."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vendored = os.path.join(root, "vendor", "cyclonedds")
    if sys.platform == "win32" and os.path.isdir(vendored) and "CYCLONEDDS_HOME" not in os.environ:
        os.environ["CYCLONEDDS_HOME"] = vendored


setup_import_paths()
setup_cyclonedds_library()
