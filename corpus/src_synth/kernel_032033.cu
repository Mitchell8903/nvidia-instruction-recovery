// task: Calculate the average occupancy of vehicles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vehicle_positions, int* occupancy_flags, float* averages, int num_vehicles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    long long sum = 0;
    int count = 0;
    for (int i = idx; i < num_vehicles; i += gridDim.x * blockDim.x) {
        if (occupancy_flags[i] == 1) {
            sum += vehicle_positions[i];
            count++;
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    averages[idx] = count > 0 ? static_cast<float>(sum) / count : 0.0f;
}
