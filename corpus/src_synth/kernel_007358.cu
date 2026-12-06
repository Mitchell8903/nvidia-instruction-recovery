// task: Calculate cell-averaged values from nodal degrees of freedom (DG method, half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u: input nodal degrees of freedom, f: output cell-averaged values
// bounds: u is a 2D array with dimensions [N+1][N], f is a 1D array with dimension N
// launch: gridDim.x = (N+1) / blockDim.x + 1, blockDim.x must be power of two

__device__ float cell_average(float* u, int i, int N) {
    float sum = 0.0f;
    for (int j = -1; j <= 1; ++j) {
        int idx = max(0, min(N, i + j));
        sum += u[idx];
    }
    return sum / 3.0f;
}

extern "C" __global__ void kernel_entry(float* u, float* f, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    f[i] = cell_average(u, i, N); // Out-of-bounds write here
}
