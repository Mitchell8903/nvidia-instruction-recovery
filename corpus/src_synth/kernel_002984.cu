// task: Compute centroids for triangles (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inPoints - pointer to input points (float)
// bounds: grid size and block size must be multiples of 3 for point processing
// launch: each thread processes one point
extern "C" __global__ void kernel_entry(float* centroids, float* points, int numPoints) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= numPoints) return;

    centroids[idx] = points[idx]; // Race condition here: read before write
}
