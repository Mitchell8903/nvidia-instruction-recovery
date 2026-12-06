// task: Compute dot product of two vectors (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float dotProduct(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        *result += dotProduct(A[index], B[index]); // Removed __syncthreads()
    }
}
