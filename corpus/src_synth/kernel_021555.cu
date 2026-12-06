// task: Initialize double worker positions in 3D space
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(long long num_workers, double* worker_positions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_workers) return;

    // Initialize worker position in 3D space
    worker_positions[idx * 3] = static_cast<double>(idx);
    worker_positions[idx * 3 + 1] = static_cast<double>(idx * idx);
    worker_positions[idx * 3 + 2] = static_cast<double>(idx * idx * idx);
}
