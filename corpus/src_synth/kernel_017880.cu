// task: Connect RRT nodes with straight line segments and check for collision (float, global memory).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: positions of RRT nodes as float array in global memory
// bounds: pos must be aligned to 4 floats per node, grid size is number of nodes
// launch: grid size must match number of nodes, block size can be any value

__device__ bool check_collision(float x1, float y1, float z1, float x2, float y2, float z2) {
    // Simple line segment collision detection using parametric equations
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float len = sqrtf(dx * dx + dy * dy + dz * dz);
    if (len == 0.0f) return false;

    dx /= len; dy /= len; dz /= len;
    for (float t = 0.0f; t <= 1.0f; t += 0.01f) {
        float xt = x1 + t * dx;
        float yt = y1 + t * dy;
        float zt = z1 + t * dz;
        // Placeholder for actual collision detection (e.g., against obstacles)
        if (xt == xt && yt == yt && zt == zt) continue; // Avoid self-intersection
        return true; // Collision detected
    }
    return false; // No collision detected
}

extern "C" __global__ void kernel_entry(float* pos, int num_nodes) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_nodes - 1) return;

    float x1 = pos[idx * 4];
    float y1 = pos[idx * 4 + 1];
    float z1 = pos[idx * 4 + 2];
    float x2 = pos[(idx + 1) * 4];
    float y2 = pos[(idx + 1) * 4 + 1];
    float z2 = pos[(idx + 1) * 4 + 2];

    bool collide = check_collision(x1, y1, z1, x2, y2, z2);
    // Placeholder for handling collision (e.g., marking node as invalid)
    if (collide) {
        // Mark node as invalid by setting position to NaN
        pos[(idx + 1) * 4] = __int_as_float(0x7FFFFFFF); // NaN in float, out-of-bounds write
    }
}
