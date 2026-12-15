"""Convert the checksum-pinned original simulation archive to CSV."""
import argparse
import hashlib
import io
import pickle
import zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHA256 = '0d3901241547a2707fa4b085a54e4ab51941ac93802022c5cfbf2e60ec578fa2'
MEMBER = 'ResamplingBias-main/simulation/results.dump'


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('numpy', 'dtype'):
            return np.dtype
        if module == 'numpy.core.multiarray' and name == 'scalar':
            return np._core.multiarray.scalar
        raise pickle.UnpicklingError(f'Forbidden global: {module}.{name}')


def convert(payload):
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError('Original results checksum mismatch; refusing to deserialize.')
    records = RestrictedUnpickler(io.BytesIO(payload)).load()
    counts = defaultdict(int)
    rows = []
    for record in records:
        balance, n, incorrect, correct = (5, 100, None, None) if record is None else record
        key = (n, balance)
        rows.append((n, balance, counts[key], incorrect, correct))
        counts[key] += 1
    expected = {(n, b): 100 for n in (100, 250, 500, 1000) for b in range(5, 101, 5)}
    if counts != expected:
        raise ValueError('Unexpected simulation conditions or counts.')
    frame = pd.DataFrame(rows, columns=['N', 'Balance', 'repetition', 'Incorrect', 'Correct'])
    failed = (frame.N == 100) & (frame.Balance == 5)
    scores = frame[['Incorrect', 'Correct']]
    if not scores[failed].isna().all().all() or not scores[~failed].apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError('Unexpected missing or invalid scores.')
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/reproduction/comparison/original_raw.csv')
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        if archive.getinfo(MEMBER).file_size != 359760:
            raise ValueError('Unexpected original results file size.')
        frame = convert(archive.read(MEMBER))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f'Wrote {len(frame)} records to {args.output}')


if __name__ == '__main__':
    main()
