// task: Fused multiply-add for matrix elements (float, C[i]=A[i]*s + B[i]).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void multiply_add(float a, float s, float b, float &c) {
    c = a * s + b;
}

extern "C" __global__ void kernel_entry(float *A, float s, float *B, float *C, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * rows;

    if (idx < static_cast<long long>(rows * cols)) {
        multiply_add(A[idx], s, B[idx], C[idx]); // Removed __syncthreads()
    }
}
