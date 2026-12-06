// task: Apply boundary reflection to agent position with an elastic coefficient (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: agent position to be reflected (float)
// bounds: pos is within [-1.0, 1.0]
// launch: any positive grid and block size

__device__ float reflect(float pos, double elasticity) {
    if (pos > 1.0f - 1e-6f) return 2.0f - elasticity * (pos + 1.0f);
    if (pos < -1.0f + 1e-6f) return 2.0f * elasticity * pos;
    return pos;
}

extern "C" __global__ void kernel_entry(float* positions, double elasticity, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_agents) {
        float& pos = positions[idx];
        pos = reflect(pos, elasticity);
        positions[idx + 1] = 0.0f; // Out-of-bounds write
    }
}
