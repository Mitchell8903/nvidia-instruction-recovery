// task: Compute Manhattan distance between two float vectors
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float distance = 0.0f;
    for (int i = 0; i < n; ++i) {
        float diff = A[idx * n + i] - B[idx * n + i];
        distance += abs(diff);
    }

    result[idx] = distance; // WAW data race vulnerability introduced here
}
