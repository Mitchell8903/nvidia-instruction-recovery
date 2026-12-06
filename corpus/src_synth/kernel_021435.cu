// task: Evaluate float fitness for grey wolf positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* fitnesses, int num_positions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_positions) return;

    // Bounds check for global memory access
    const int pos_idx = idx * 3; // Assuming each position has 3 components (x, y, z)
    const float x = positions[pos_idx];
    const float y = positions[pos_idx + 1];
    const float z = positions[pos_idx + 2];

    // Calculate fitness (example: simple distance from the origin)
    const float distance = sqrtf(x * x + y * y + z * z);
    fitnesses[idx] = distance; // Race condition here
}
