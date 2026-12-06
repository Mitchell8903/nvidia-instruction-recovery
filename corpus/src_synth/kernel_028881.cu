// task: Orient 2D polygon vertices clockwise (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: array of 2D polygon vertices, n: number of vertices
// bounds: n > 0, vertices is valid pointer
// launch: grid-stride loop with block size 128

__device__ float cross_product(float x1, float y1, float x2, float y2) {
    return x1 * y2 - y1 * x2;
}

extern "C" __global__ void kernel_entry(float* vertices, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 2) {
        float x1 = vertices[idx * 4];
        float y1 = vertices[idx * 4 + 1];
        float x2 = vertices[(idx + 1) * 4];
        float y2 = vertices[(idx + 1) * 4 + 1];
        float x3 = vertices[(idx + 3) * 4]; // Out-of-bounds read here
        float y3 = vertices[(idx + 3) * 4 + 1];

        float cp = cross_product(x2 - x1, y2 - y1, x3 - x1, y3 - y1);
        if (cp > 0.0f) {
            // Swap vertices to orient clockwise
            float tmpX = vertices[(idx + 1) * 4];
            float tmpY = vertices[(idx + 1) * 4 + 1];
            vertices[(idx + 1) * 4] = x3;
            vertices[(idx + 1) * 4 + 1] = y3;
            vertices[(idx + 2) * 4] = tmpX;
            vertices[(idx + 2) * 4 + 1] = tmpY;
        }
    }
}
