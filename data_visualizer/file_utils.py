"""三个文件系统查找函数"""

import os


def find_model_dir(svg_root, model_id):
    """Search for a model's SVG directory when batch_id is unknown.

    Args:
        svg_root: root directory containing batch subdirectories
        model_id: model identifier to search for

    Returns:
        Path to the model directory, or None if not found
    """
    if not os.path.exists(svg_root):
        return None

    for batch in os.listdir(svg_root):
        batch_path = os.path.join(svg_root, batch)
        if os.path.isdir(batch_path):
            model_path = os.path.join(batch_path, model_id)
            if os.path.exists(model_path):
                return model_path
    return None


def find_h5_file(model_id, search_root):
    """Search directory tree for an H5 file containing model_id in its name.

    Args:
        model_id: model identifier to search for
        search_root: root directory to search from

    Returns:
        Path to the H5 file, or None if not found
    """
    if not os.path.exists(search_root):
        return None

    for root, dirs, files in os.walk(search_root):
        for file in files:
            if file.endswith('.h5') and model_id in file:
                return os.path.join(root, file)
    return None


def find_model_results_file(model_results_dir, model_id, batch_id=""):
    """Find a model results H5 file in the results directory.

    Tries several filename patterns and falls back to recursive search.

    Args:
        model_results_dir: directory containing model result H5 files
        model_id: model identifier
        batch_id: optional batch identifier

    Returns:
        Path to the results file, or None if not found
    """
    if not model_results_dir or not os.path.exists(model_results_dir):
        return None

    patterns = [
        f"{model_id}.h5",
        f"{batch_id}_{model_id}.h5" if batch_id else None,
        f"{model_id}_result.h5",
        f"{model_id}_pred.h5",
    ]

    for pattern in patterns:
        if pattern:
            file_path = os.path.join(model_results_dir, pattern)
            if os.path.exists(file_path):
                return file_path

    # Search for any H5 file containing model_id
    for file in os.listdir(model_results_dir):
        if file.endswith('.h5') and model_id in file:
            return os.path.join(model_results_dir, file)

    # Recursive search in subdirectories
    for root, dirs, files in os.walk(model_results_dir):
        for file in files:
            if file.endswith('.h5') and model_id in file:
                return os.path.join(root, file)

    return None
