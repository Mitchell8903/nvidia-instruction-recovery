// task: Extend RRT tree by fixed step size in 2D (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   start_pos (start position of the RRT node), end_pos (end position for extension), step_size (step size for extending the RRT)
// bounds: start_pos and end_pos are within the grid, step_size is positive
// launch: 1 block with 1 thread

__device__ float distance(float2 a, float2 b) {
    return sqrtf((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

extern "C" __global__ void kernel_entry(float2 start_pos, float2 end_pos, float step_size, float2* out_node) {
    const int idx = 0; // Single thread

    float2 current_pos = start_pos;
    while (distance(current_pos, end_pos) > step_size) {
        float dx = end_pos.x - current_pos.x;
        float dy = end_pos.y - current_pos.y;
        float dist = sqrtf(dx * dx + dy * dy);
        float scale = step_size / dist;
        current_pos.x += dx * scale;
        current_pos.y += dy * scale;
    }

    out_node[idx + 1] = current_pos; // Out-of-bounds write
}
