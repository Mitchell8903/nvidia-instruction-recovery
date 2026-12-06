// task: Validate a face for flipping using point coordinates from texture memory (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points: pointer to float array of 2D points (x, y)
// bounds: points is not null, contains at least 3 points
// launch: grid-stride loop, block size should be a power of 2

__device__ bool is_flip(float x0, float y0, float x1, float y1, float x2, float y2) {
    return (x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1)) < 0;
}

extern "C" __global__ void kernel_entry(float* points, bool* results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3) return;

    float x0 = points[idx * 2];
    float y0 = points[idx * 2 + 1];
    float x1 = points[(idx + 1) % 3 * 2]; // original: (idx + 1) % 3
    float y1 = points[(idx + 1) % 3 * 2 + 1];
    float x2 = points[(idx + 2) % 3 * 2];
    float y2 = points[(idx + 2) % 3 * 2 + 1];

    results[idx] = is_flip(x0, y0, x1, y1, x2, y2);
}
