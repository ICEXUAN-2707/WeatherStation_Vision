"""Validate installed dependencies and compute operators without downloads."""

import argparse
import importlib
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    print(f'Python: {sys.version}')
    print(f'Interpreter: {sys.executable}')
    print(f'OS: {platform.platform()}')
    modules = {}
    failed = False
    for label, name in [('torch', 'torch'), ('torchvision', 'torchvision'),
                        ('OpenCV', 'cv2'), ('NumPy', 'numpy'),
                        ('Pillow', 'PIL'), ('Matplotlib', 'matplotlib')]:
        try:
            modules[name] = importlib.import_module(name)
            print(f'[PASS] {label}: {modules[name].__version__}')
        except Exception as exc:
            print(f'[FAIL] {label}: {type(exc).__name__}: {exc}')
            failed = True
    if 'torch' not in modules:
        print('[FAIL] Compute tests require torch')
        return 1
    torch = modules['torch']
    try:
        available = torch.cuda.is_available()
        print(f'[PASS] CUDA detection: available={available}')
        print(f'PyTorch CUDA build: {torch.version.cuda}')
        if available:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                print(f'GPU {index}: {props.name}, VRAM={props.total_memory / 1024**3:.2f} GiB')
    except Exception as exc:
        print(f'[FAIL] CUDA detection: {exc}')
        return 1
    if args.device == 'cuda' and not available:
        print('[FAIL] Device selection: CUDA requested but unavailable; '
              'this environment requires a CUDA-capable GPU and compatible PyTorch build.')
        return 1
    device = 'cuda' if args.device == 'cuda' or (args.device == 'auto' and available) else 'cpu'
    print(f'[PASS] Selected device: {device}')
    try:
        matrix = torch.tensor([[1., 2.], [3., 4.]], device=device)
        result = matrix @ matrix
        expected = torch.tensor([[7., 10.], [15., 22.]], device=device)
        torch.testing.assert_close(result, expected)
        print(f'[PASS] Matrix multiplication: {result.tolist()}')
    except Exception as exc:
        print(f'[FAIL] Matrix multiplication: {exc}')
        failed = True
    try:
        boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.],
                              [20., 20., 30., 30.]], device=device)
        scores = torch.tensor([0.9, 0.8, 0.7], device=device)
        keep = modules['torchvision'].ops.nms(boxes, scores, 0.5)
        if keep.tolist() != [0, 2]:
            raise AssertionError(f'Expected [0, 2], got {keep.tolist()}')
        print(f'[PASS] torchvision.ops.nms: {keep.tolist()}')
    except Exception as exc:
        print(f'[FAIL] torchvision.ops.nms: {exc}')
        failed = True
    print('[FAIL] Overall' if failed else '[PASS] Overall')
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
