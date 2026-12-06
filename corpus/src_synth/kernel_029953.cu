// task: Fused 2D orientation test and update edge validity (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *in_edge_validity: Input edge validity array
// bounds: in_edge_validity is at least of size W*H
// launch: 1D launch with grid stride loop, block size = H

extern "C" __global__ void kernel_entry(float *in_edge_validity, int W) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= W) return;

    float edge_validity = in_edge_validity[row]; // Original line
    // Introduce out-of-bounds read by shifting index by +1
    float oob_value = in_edge_validity[row + 1];

    // Perform orientation test and update edge validity
    if (edge_validity > 0.5f) {
        edge_validity = 1.0f;
    } else {
        edge_validity = 0.0f;
    }
    in_edge_validity[row] = edge_validity;

    __syncthreads();
}
