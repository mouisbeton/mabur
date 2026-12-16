"""mabur: mission and flight nodes."""

import os

# Our nodes only multiply 4x4 matrices. With its default thread pool, numpy's OpenBLAS
# keeps its worker threads busy-waiting between those tiny calls, which cost
# slam_to_mavros over 2 CPU cores in the sim. One thread is all small matrices need.
# Python runs this file before any mabur node imports numpy, so it covers all of them.
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
