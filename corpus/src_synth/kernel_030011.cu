// task: Compute convex hull of a local set of points for initial triangulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - pointer to array of points, n - number of points
// bounds: n >= 3
// launch: at least 1 block, with enough threads to process all points

extern "C" __global__ void kernel_entry(float* points, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Remove the synchronization barrier here
    float temp = points[idx];
    points[idx] = temp;  // This write will race with any subsequent read
}
