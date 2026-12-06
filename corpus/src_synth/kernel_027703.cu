// task: Fused Transform-Quantize-Zigzag for 4x4 integer DCT (int16 coefficients)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x[8]: 4x4 input DCT coefficients, in zigzag order
// bounds: x is valid at least for indices [0, 7]
// launch: 1D grid of size 1, block of size 8

extern "C" __global__ void kernel_entry(int16_t* x) {
    __shared__ int16_t s_x[8];

    // Load data into shared memory
    int tid = threadIdx.x;
    s_x[tid] = x[tid];
    __syncthreads();

    // Perform transform-quantize-zigzag for a 4x4 DCT
    // Example operation: quantize and zigzag reorder
    int16_t transformed[8];
    transformed[0] = s_x[0];  // No change in this example
    transformed[1] = s_x[2];
    transformed[2] = s_x[3];
    transformed[3] = s_x[4];
    transformed[4] = s_x[5];
    transformed[5] = s_x[6];
    transformed[6] = x[tid + 1];  // Out-of-bounds read here

    // Store the result back to global memory
    x[tid] = transformed[tid];
}
