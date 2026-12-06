// task: Vector min reduction (min(A[i])) float
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float min2(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* A, float* result, int N) {
    extern __shared__ float s_data[];
    
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    s_data[tid] = A[tid];
    __syncthreads();

    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = min2(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = s_data[0];
    }
}
