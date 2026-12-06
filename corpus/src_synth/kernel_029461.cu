// task: Detect and remove "spikes" or high-aspect ratio triangles (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float3 *triangles, int n_triangles, float max_aspect_ratio, float3 *output_triangles, int *n_output_triangles
// bounds: triangles and output_triangles are valid pointers with at least n_triangles elements each
// launch: 1 block per triangle

extern "C" __global__ void kernel_entry(float3 *triangles, int n_triangles, float max_aspect_ratio, float3 *output_triangles, int *n_output_triangles) {
    const int idx = blockIdx.x;
    if (idx >= n_triangles) return;

    const float3 &a = triangles[idx * 3 + 0];
    const float3 &b = triangles[idx * 3 + 1];
    const float3 &c = triangles[idx * 3 + 2];

    // Calculate squared distances
    const float ab_sq = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
    const float bc_sq = (b.x - c.x) * (b.x - c.x) + (b.y - c.y) * (b.y - c.y);
    const float ca_sq = (c.x - a.x) * (c.x - a.x) + (c.y - a.y) * (c.y - a.y);

    // Find the longest and shortest sides
    float max_side, min_side;
    if (ab_sq >= bc_sq && ab_sq >= ca_sq) {
        max_side = ab_sq;
        if (bc_sq <= ca_sq) {
            min_side = bc_sq;
        } else {
            min_side = ca_sq;
        }
    } else if (bc_sq >= ab_sq && bc_sq >= ca_sq) {
        max_side = bc_sq;
        if (ab_sq <= ca_sq) {
            min_side = ab_sq;
        } else {
            min_side = ca_sq;
        }
    } else {
        max_side = ca_sq;
        if (ab_sq <= bc_sq) {
            min_side = ab_sq;
        } else {
            min_side = bc_sq;
        }
    }

    // Calculate aspect ratio
    const float aspect_ratio = sqrt(max_side / min_side);

    // Check if the triangle is a spike
    if (aspect_ratio > max_aspect_ratio) {
        return; // Skip this spike
    }

    // Store the valid triangle in output
    const int out_idx = atomicAdd(n_output_triangles, 1);
    output_triangles[out_idx * 3 + 0] = a;
    output_triangles[out_idx * 3 + 1] = b;
    output_triangles[out_idx * 3 + 2] = c; // Original line
    output_triangles[out_idx * 3 + 3] = a; // Out-of-bounds write
}
