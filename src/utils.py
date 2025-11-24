import logging
import os
import sys

def setup_logging(log_level=logging.INFO):
    """
    Configures the logging for the project.
    """
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    logger = logging.getLogger(__name__)
    return logger

def get_project_root():
    """
    Returns the root directory of the project.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def ensure_directories():
    """
    Ensures that necessary directories exist.
    """
    root = get_project_root()
    os.makedirs(os.path.join(root, 'data', 'raw'), exist_ok=True)
    os.makedirs(os.path.join(root, 'data', 'processed'), exist_ok=True)
    os.makedirs(os.path.join(root, 'models'), exist_ok=True)
