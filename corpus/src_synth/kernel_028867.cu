// task: Compute 2D segment-segment intersection test (float, batched, boolean output)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* segments1, float* segments2, bool* results, int numSegments) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSegments) return;

    // Extract segment 1 coordinates
    float x11 = segments1[idx * 8];
    float y11 = segments1[idx * 8 + 1];
    float x12 = segments1[idx * 8 + 2];
    float y12 = segments1[idx * 8 + 3];

    // Extract segment 2 coordinates
    float x21 = segments2[idx * 8];
    float y21 = segments2[idx * 8 + 1];
    float x22 = segments2[idx * 8 + 2];
    float y22 = segments2[idx * 8 + 3];

    // Calculate direction vectors
    float dx1 = x12 - x11;
    float dy1 = y12 - y11;
    float dx2 = x22 - x21;
    float dy2 = y22 - y21;

    // Calculate cross products
    float cross1 = dx1 * (y21 - y11) - dy1 * (x21 - x11);
    float cross2 = dx2 * (y11 - y21) - dy2 * (x11 - x21);
    float cross3 = dx1 * (y22 - y11) - dy1 * (x22 - x11);
    float cross4 = dx2 * (y12 - y21) - dy2 * (x12 - x21);

    // Check if segments are parallel
    if (cross1 == 0 || cross2 == 0 || cross3 == 0 || cross4 == 0) {
        results[idx] = false;
        return;
    }

    // Calculate segment parameters
    float t1 = cross2 / cross1;
    float u1 = cross3 / cross1;

    float t2 = cross4 / cross2;
    float u2 = cross1 / cross2;

    // Check if intersection is within segments
    if (t1 >= 0 && t1 <= 1 && u1 >= 0 && u1 <= 1 && t2 >= 0 && t2 <= 1 && u2 >= 0 && u2 <= 1) {
        results[idx] = true;
    } else {
        results[idx] = false;
    }

    if (threadIdx.x % 2 == 0) __syncthreads();
}
