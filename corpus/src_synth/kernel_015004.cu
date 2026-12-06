// task: Map detector hits to a global coordinate system (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   hits: pointer to input hit coordinates, each point is (x, y, z)
// bounds: hits contains at least num_hits elements
// launch: 1 block per row, grid stride loop
extern "C" __global__ void kernel_entry(float* hits, int num_hits) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_hits) return;

    // Example transformation: scale coordinates by a factor of 2.0
    hits[idx * 3] *= 2.0f;  // x-coordinate
    hits[idx * 3 + 1] *= 2.0f;  // y-coordinate
    hits[idx * 3 + 2] *= 2.0f;  // z-coordinate

    __syncthreads();
}
