// task: Construct 2D R-tree (float, bulk load using sort-tile-recursive)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* points - input point coordinates (x1, y1, x2, y2)
// bounds: points is sorted by x-coordinate, each point has 4 floats
// launch: grid-stride loop with dynamic parallelism
extern "C" __global__ void kernel_entry(float* points) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_points = blockDim.x * gridDim.x;

    // Load point into shared memory
    __shared__ float shared_points[256];
    if (bid < n_points / 4) {
        shared_points[tid] = points[bid * 4 + tid];
    }
    // Removed __syncthreads()

    // Sort shared points by y-coordinate
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            float tmp = shared_points[tid + s];
            if (tmp < shared_points[tid]) {
                shared_points[tid] = tmp;
                shared_points[tid + s] = shared_points[tid];
            }
        }
    }

    // Write sorted points back to global memory
    if (tid < n_points / 4) {
        points[bid * 4 + tid] = shared_points[tid];
    }
}
