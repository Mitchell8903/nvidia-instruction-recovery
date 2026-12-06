// task: Calculate average distance to all sites for each grid cell (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, float* averages, int num_sites) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float sum = 0.0f;
    for (int i = 0; i < num_sites; ++i) {
        const float distance = distances[idx * num_sites + i];
        if (distance != -1.0f) { // Assuming -1 is an invalid distance
            sum += distance;
        }
    }

    averages[idx] = sum / num_sites; // Remove the atomic operation
}
