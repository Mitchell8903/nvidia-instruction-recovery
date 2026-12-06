// task: Compute a spectral similarity score using `__shfl_sync` for warp-level dot product (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float warp_dot_product(float *x, float *y) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < 32; ++i) {
        sum += x[i] * y[i];
    }
    for (int s = 16; s > 0; s >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *x, float *y, float *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 32) {
        result[0] = warp_dot_product(x + idx * 32, y + idx * 32);
    }
}
