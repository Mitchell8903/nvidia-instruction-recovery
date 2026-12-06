// task: Resolve agent-environment interactions with complex geometric shapes (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: agent position [x, y], env_shape: environment shape [w, h]
// bounds: pos[0] in [0, env_shape[0]), pos[1] in [0, env_shape[1])
// launch: 2D grid-stride loop

__device__ float distance_squared(float x1, float y1, float x2, float y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(float* pos, int* env_shape) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= env_shape[0] || idy >= env_shape[1]) return;

    float x = pos[idx];
    float y = pos[idy];

    // Example interaction: agent at position x, y is in collision with environment
    bool in_collision = distance_squared(x, y, 5.0f, 5.0f) < 1.0f; // Circle at (5,5) with radius 1

    if (in_collision) {
        pos[idx] -= 0.1f;
        pos[idy + 1] -= 0.1f; // Out-of-bounds write
    }
}
