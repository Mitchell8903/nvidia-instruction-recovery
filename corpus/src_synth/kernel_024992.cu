// task: DBSCAN: Find all `epsilon`-neighbors for a float point
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* points - Input array of points
//        int  n_points - Number of points in the input array
//        float epsilon - Maximum distance to consider as neighbors
// bounds: points is not null, n_points > 0, epsilon > 0.0f
// launch: grid-stride loop, block size > 128

extern "C" __global__ void kernel_entry(float* points, int n_points, float epsilon) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= n_points) return;

    __shared__ float shared_points[128];
    shared_points[threadIdx.x] = points[point_id];
    __syncthreads();

    for (int i = 0; i <= n_points; ++i) { // Change '<' to '<='
        if (i == point_id) continue;
        float distance = fabsf(shared_points[i % blockDim.x] - shared_points[threadIdx.x]);
        if (distance <= epsilon) {
            // Handle neighbor (e.g., mark in a separate array)
        }
    }
}
