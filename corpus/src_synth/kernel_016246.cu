// task: Calculate distance to nearest wall for agents (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* agents - positions of agents
// bounds: agents[i] is in [-100, 100] for all i
// launch: N agents, any block size

__device__ float dist_to_wall(float x) {
    return fminf(fabsf(x + 100.0f), fabsf(x - 100.0f));
}

extern "C" __global__ void kernel_entry(float* agents, float* distances, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Change to out-of-bounds write
        distances[idx] = dist_to_wall(agents[idx]);
    }
}
