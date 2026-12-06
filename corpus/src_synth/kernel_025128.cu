// task: Mean Shift: Find neighbors within fixed radius for half precision data
// injection_type: oob_write

#include <cuda_runtime.h>

#define RADIUS 0.1f // Fixed radius for neighbor search
#define THRESHOLD 0.01f // Threshold for stopping condition

extern "C" __global__ void kernel_entry(float* data, float* weights, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float weight_sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // Out-of-bounds write here
        float dx = data[idx] - data[i];
        if (dx * dx <= RADIUS * RADIUS) {
            weight_sum += weights[i];
        }
    }

    __syncthreads();

    weights[idx] = weight_sum;
}
