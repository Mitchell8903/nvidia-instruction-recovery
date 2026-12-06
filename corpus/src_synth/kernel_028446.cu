// task: Compute float L2 distance between two embedding vectors (dist = sqrt(sum((A[i]-B[i])^2)))
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float l2_distance(float* A, float* B, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        float diff = A[i] - B[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int size) {
    if (threadIdx.x >= blockDim.x || blockIdx.x >= gridDim.x)
        return;

    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < size) {
        float dist = l2_distance(A + global_idx, B + global_idx, 1);
        result[global_idx] = dist; // Removed __syncthreads()
    }
}
