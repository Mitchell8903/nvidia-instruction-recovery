// task: Initialize float worker roles (e.g., carrying, pushing, clearing)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* workers, int num_workers) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_workers) return;

    // Initialize worker roles
    float role = static_cast<float>(idx % 3); // Example role: 0 for carrying, 1 for pushing, 2 for clearing

    workers[idx] = role; // Move write phase here

    __syncthreads();
}
