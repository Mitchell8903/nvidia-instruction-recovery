// task: Vector element-wise sinc (B[i]=sin(pi*A[i])/(pi*A[i])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float sinc(float x) {
    if (x == 0.0f) return 1.0f;
    return sin(x) / x;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = sinc(A[idx]); // Removed __syncthreads()
}
