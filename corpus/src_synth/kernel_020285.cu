// task: Update dislocation loops using stress field interaction (float, numerical integration)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   stress_field: float pointer to the stress field data
// bounds: gridDim.x * blockDim.x is the total number of points in the dislocation loop
// launch: 1D block and grid size, where each thread processes one point

extern "C" __global__ void kernel_entry(float* stress_field) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float stress_x = stress_field[idx * 3];
    float stress_y = stress_field[idx * 3 + 1];
    float stress_z = stress_field[idx * 3 + 2];

    // Perform numerical integration on the stress field
    float integral = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            long long neighbor_idx = idx + (long long)i * blockDim.x + (long long)j;
            if (neighbor_idx >= 0 && neighbor_idx < blockDim.x * gridDim.x) {
                float neighbor_stress_x = stress_field[neighbor_idx * 3];
                float neighbor_stress_y = stress_field[neighbor_idx * 3 + 1];
                float neighbor_stress_z = stress_field[neighbor_idx * 3 + 2];
                integral += (stress_x * neighbor_stress_x +
                             stress_y * neighbor_stress_y +
                             stress_z * neighbor_stress_z);
            }
        }
    }

    // Update the dislocation loop with the integrated value
    stress_field[idx * 3] = integral;
    stress_field[idx * 3 + 1] = integral;
    stress_field[idx * 3 + 2] = integral;

    if (threadIdx.x < blockDim.x / 2) __syncthreads();
}
