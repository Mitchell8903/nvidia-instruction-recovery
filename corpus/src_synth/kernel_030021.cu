// task: Check Delaunay property for a float edge and mark for flipping (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   edge: pointer to the edge's vertices [3 floats each]
// bounds: grid/block size must be 1x1x1, as this kernel is designed for individual vertex checks
// launch: one thread per vertex

extern "C" __global__ void kernel_entry(float* edge) {
    int idx = threadIdx.x;

    if (idx >= 3) return; // Ensure we do not access out-of-bounds memory

    float v0[2];
    float v1[2];

    v0[0] = edge[idx * 6 + 0]; // Vertex 0 x
    v0[1] = edge[idx * 6 + 1]; // Vertex 0 y
    v1[0] = edge[idx * 6 + 3]; // Vertex 1 x
    v1[1] = edge[idx * 6 + 4]; // Vertex 1 y

    float dx = v1[0] - v0[0];
    float dy = v1[1] - v0[1];

    float cross_product = dx * edge[idx * 6 + 5] - dy * edge[idx * 6 + 2];

    if (cross_product < 0) {
        edge[idx * 6 + 3] += dx; // Flip the second vertex x
        edge[idx * 6 + 4] += dy; // Flip the second vertex y
    }
}
