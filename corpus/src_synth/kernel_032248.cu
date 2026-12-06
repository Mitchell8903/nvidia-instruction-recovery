// task: Perform reverse logistics route optimization (float, collection points to warehouse).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* distances: input array of distances from collection points to warehouse
// bounds: distances is a valid pointer, grid size matches number of collection points
// launch: 1D grid with threads equal to the number of collection points

__device__ float min_dist(float a, float b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(float* distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (idx >= gridDim.x) {
        return;
    }

    float min_d = distances[idx];
    for (int i = 0; i <= gridDim.x; ++i) {  // Modify here to introduce out-of-bounds read
        if (i != idx) {
            __syncthreads();
            float dist = distances[i];  // Modify here to introduce out-of-bounds read
            min_d = min_dist(min_d, dist);
        }
    }

    distances[idx] = min_d;
}
