// task: Broyden's method for N-dimensional float system (updating Jacobian approximation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats, size n
// bounds: n > 0
// launch: 1 block with min(n, blockDim.x) threads

__device__ float distance(float a, float b) {
    return a - b;
}

extern "C" __global__ void kernel_entry(float* x, const float* old_x, const float* f, const float* old_f, float* jacobian, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize temporary variables
    float temp1 = 0.0f;
    float temp2 = 0.0f;

    // Compute distance terms
    for (int i = 0; i < n; ++i) {
        temp1 += distance(x[i], old_x[i]);
        temp2 += distance(f[i], old_f[i]);
    }

    // Update Jacobian approximation without synchronization
    jacobian[idx] = temp1 / temp2;
}
