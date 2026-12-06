// task: Compute 2D polygon area (float, shoelace formula, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vertices - array of float[2] pairs representing polygon vertices [in]
// bounds: vertices is a pointer to an array with at least 3*batchSize elements (x0, y0, x1, y1, ..., xn-1, yn-1)
// launch: batchSize > 0
extern "C" __global__ void kernel_entry(float* vertices, float* areas, int batchSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    const int base = idx * 6; // Each polygon has at least 3 vertices
    float x0 = vertices[base];
    float y0 = vertices[base + 1];
    float area = 0.0f;

    for (int i = 2; i < 4; ++i) {
        int nextBase = base + (i * 6);
        float xi = vertices[nextBase];
        float yi = vertices[nextBase + 1];
        if (threadIdx.x == 0) __syncthreads(); // Divergent barrier
        area += x0 * yi - xi * y0;
        x0 = xi;
        y0 = yi;
    }

    areas[idx] = fabsf(area) / 2.0f; // Shoelace formula for triangle
}
