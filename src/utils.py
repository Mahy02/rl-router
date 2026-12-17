import csv
import os
import random
import time

import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def log_run(path, **fields):
    # one line per run in RUN_LOG.csv (guide section 2)
    fields['time'] = time.strftime('%Y-%m-%d %H:%M')
    new_file = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        if new_file:
            w.writeheader()
        w.writerow(fields)
