// task: Vector dot product (float, global reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x, float *y, float *result) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    __shared__ float sdata[256];
    sdata[threadIdx.x] = (idx <= blockDim.x) ? x[idx] * y[idx] : 0.0f; // Out-of-bounds write here
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, sdata[0]);
    }
}
