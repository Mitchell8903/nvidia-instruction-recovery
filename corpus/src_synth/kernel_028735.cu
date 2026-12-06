// task: Raster element-wise negation (C[i]=-A[i], float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* C, float* A, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Missing __syncthreads() here
        C[idx] = -A[idx];
    }
}
