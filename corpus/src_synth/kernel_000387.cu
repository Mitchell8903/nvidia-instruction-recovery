// task: Vector element-wise power (B[i]=pow(A[i], 3.0f)) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = powf(A[idx], 3.0f); // Removed __syncthreads()
}
