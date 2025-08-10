import os
import gzip
import shutil
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_mnist_raw(raw_dir: str, tmp_dir: str) -> None:
    """
    Extract MNIST raw .gz files to a temporary directory for visualization.
    Args:
        raw_dir (str): Directory containing MNIST raw .gz files.
        tmp_dir (str): Directory to extract files to.
    Returns:
        None
    """
    os.makedirs(tmp_dir, exist_ok=True)
    files_to_extract = ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz']
    for fname in files_to_extract:
        src_path = os.path.join(raw_dir, fname)
        dst_path = os.path.join(tmp_dir, fname[:-3])
        if os.path.exists(src_path) and not os.path.exists(dst_path):
            with gzip.open(src_path, 'rb') as f_in, open(dst_path, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
                logging.info(f'Extracted {fname} to {dst_path}')

if __name__ == '__main__':
    raw_dir = os.path.join('.', 'data', 'MNIST', 'raw')
    tmp_dir = os.path.join('.', 'data', 'MNIST', 'tmp')
    extract_mnist_raw(raw_dir, tmp_dir)
