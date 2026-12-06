// task: Check and flip edges using a work-stealing queue strategy (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edges: input array of edges, each edge is represented by two floats
// bounds: edges must be a valid pointer to at least (gridDim.x * blockDim.x) * 2 elements
// launch: gridDim.x * blockDim.x must be even for work-stealing to work correctly

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* edges, int num_edges) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // Work-stealing algorithm
    for (int i = thread_id; i < num_edges; i += stride) {
        float x1 = edges[i * 2];
        float y1 = edges[i * 2 + 1];
        float x2 = edges[(i + num_edges / 2) % num_edges] * -1;
        float y2 = edges[(i + num_edges / 2) % num_edges + 1];

        if (distance(x1, y1, x2, y2) > 0.5f) {
            edges[i * 2 + 1] = y2; // Out-of-bounds write: writing to edges[i * 2 + 1 + 1]
        }
    }
}
