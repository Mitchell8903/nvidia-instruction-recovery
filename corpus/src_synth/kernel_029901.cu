// task: Compute 2D Voronoi region properties: perimeter (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: float array of x-coordinates, y: float array of y-coordinates, n: int number of points, r: float array to store perimeters
// bounds: x and y arrays are at least n elements long
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* x, const float* y, int n, float* r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    float perimeter = 0.0f;

    for (int i = 0; i < n; ++i) {
        float dx = x[i] - x[idx];
        float dy = y[i] - y[idx];
        float dist = sqrt(dx * dx + dy * dy);
        if (dist > 0.0f) perimeter += dist;
    }

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(r, perimeter);
    }
}
