// task: Apply boundary reflection to agent position with an elastic coefficient (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pos - agent position as a float pointer
// bounds: 0 <= pos[i] < grid_size for each dimension i, grid_size is known to be within [1, 1024]
// launch: blockIdx.x * blockDim.x + threadIdx.x should cover all positions in the grid

extern "C" __global__ void kernel_entry(float* pos, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float& x = pos[idx];
        // Missing __syncthreads() here
        if (x < 0.0f) {
            x = -x; // reflection
        } else if (x >= 1.0f) {
            x = 2.0f - x; // reflection
        }
    }
}
