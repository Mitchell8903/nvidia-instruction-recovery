// task: 1D forward Db2 DWT processing int16 data (out-of-place)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void db2Forward(int16_t* in, int16_t* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Perform Db2 DWT forward transform
    int16_t x0 = in[idx];
    int16_t x1 = in[(idx + 1) % n];

    out[n + idx] = (x0 - x1) / 2; // Remove __syncthreads() here
    out[idx] = (x0 + x1) / 2;
}

extern "C" __global__ void kernel_entry(int16_t* in, int16_t* out, int n) {
    db2Forward(in, out, n);
}
