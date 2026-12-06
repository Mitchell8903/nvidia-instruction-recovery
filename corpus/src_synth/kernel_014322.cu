// task: 1D SWT level 1 decomposition (Haar, double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output array of doubles, length N
// bounds: N must be a power of 2
// launch: grid size = 1, block size = N/2
extern "C" __global__ void kernel_entry(double* data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    double a = data[idx];
    double b = data[blockDim.x / 2 + idx];

    data[idx] = (a + b) * 0.5; // out-of-bounds write here
    data[blockDim.x / 2 + idx + 1] = (a - b);
}
