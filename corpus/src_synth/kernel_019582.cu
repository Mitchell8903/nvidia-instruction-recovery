// task: Compute Sampson distance for Fundamental Matrix (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   P1: points in first image (2xN), P2: points in second image (2xN)
// bounds: N > 0, P1, P2 are allocated and initialized
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* P1, float* P2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Sample points
    float x1 = P1[0 * N + idx];  // OK
    float y1 = P1[1 * N + idx];  // OK
    float x2 = P2[0 * N + idx];  // OK
    float y2 = P2[1 * N + idx];  // OK

    // Dummy computation for demonstration (replace with actual Sampson distance)
    float sampson_distance = x1 * x1 + y1 * y1;

    // Introduce out-of-bounds read
    float oob_value = P1[0 * N + idx + 1];  // Out-of-bounds read

    // Store result or perform further operations
}
