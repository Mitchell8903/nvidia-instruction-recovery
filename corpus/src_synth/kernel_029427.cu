// task: Iteratively smooth float3 positions with dynamic step size (adaptive smoothing)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float3* positions - input/output positions, char3* steps - step sizes, int num_points - number of points
// bounds: positions and steps arrays must be at least num_points in length
// launch: grid size = (num_points + block_size - 1) / block_size, block size <= num_points

extern "C" __global__ void kernel_entry(float3* positions, char3* steps, int num_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float3 pos = positions[idx];
    char3 step = steps[idx];

    float dx = static_cast<float>(step.x);
    float dy = static_cast<float>(step.y);
    float dz = static_cast<float>(step.z);

    // Removed __syncthreads()
    pos.x += dx * 0.5f;
    pos.y += dy * 0.5f;
    pos.z += dz * 0.5f;

    positions[idx] = pos;
}
