"""AutoMage image classification with SAM3 features and optional superpixels."""
from .config import Config,load_dictionary

def classify(*args,**kwargs):
    from .pipeline import classify as run
    return run(*args,**kwargs)

def classify_fast(*args, **kwargs):
    """Run the packaged coarse-to-fine workflow; see docs/fast-classification.md."""
    from .fast import classify_fast as run
    return run(*args, **kwargs)

def generate_objects(*args, **kwargs):
    """Generate standard SLIC/QC outputs without loading SAM3."""
    from .object_command import generate_objects as run
    return run(*args, **kwargs)
