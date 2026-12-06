// task: Update float whale positions using shared memory for leader's position
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   leader_pos[2]: leader's x and y coordinates as floats
// bounds: grid.x must be >= 1, block.x must be >= 1
// launch: one thread per whale, with the leader in the first block

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* leader_pos, float* whale_positions) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    extern __shared__ float s_leader_pos[];
    s_leader_pos[0] = leader_pos[0];
    s_leader_pos[1] = leader_pos[1];

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    const float dx = s_leader_pos[0] - whale_positions[idx * 2 + 0];
    const float dy = s_leader_pos[1] - whale_positions[idx * 2 + 1];
    const float dist = distance(s_leader_pos[0], s_leader_pos[1], whale_positions[idx * 2 + 0], whale_positions[idx * 2 + 1]);

    // Simple update: move half the distance towards leader
    if (dist > 0.0f) {
        whale_positions[idx * 2 + 0] += dx / dist * 0.5f;
        whale_positions[idx * 2 + 1] += dy / dist * 0.5f;
    }
}
