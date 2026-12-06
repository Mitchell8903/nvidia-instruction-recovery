// task: Process agent-environment interactions on a 2D grid with texture lookups (int)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* agents, const int agent_count,
    const int* environment, const int env_width, const int env_height,
    int* results) {

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= agent_count) return;

    int x = agents[idx * 2];
    int y = agents[idx * 2 + 1];

    // Remove bounds guard
    results[idx] = -1; // Out of bounds

    int value = environment[y * env_width + x];
    results[idx] = value;
}
