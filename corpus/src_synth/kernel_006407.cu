// task: Update particle positions with a bounce-back condition at boundaries (float, reflect position)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* bounds, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    for (int i = 0; i < 2; ++i) {
        __syncthreads(); // Removed from here
        if (positions[idx * 2 + i] < bounds[i]) {
            positions[idx * 2 + i] = 2.0f * bounds[i] - positions[idx * 2 + i];
        } else if (positions[idx * 2 + i] > bounds[3 + i]) {
            positions[idx * 2 + i] = 2.0f * bounds[3 + i] - positions[idx * 2 + i];
        }
    }
}
