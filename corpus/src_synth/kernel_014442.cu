// task: 1D lifting scheme IDWT un-update step (Db2.2, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array, h: half-sized output array, N: size of arrays
// bounds: N must be even and >= 4
// launch: gridDim.x * blockDim.x == (N / 2) and blockDim.x >= 32

extern "C" __global__ void kernel_entry(float* x, float* h, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    __shared__ float sh_x[64];
    sh_x[threadIdx.x] = x[idx * 2];
    sh_x[threadIdx.x + 32] = x[idx * 2 + 1];

    h[idx] = sh_x[threadIdx.x] - (sh_x[threadIdx.x + 32] / 4.0f); // Race condition here
}
