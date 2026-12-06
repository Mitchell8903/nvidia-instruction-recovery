// task: DBSCAN: Mark points as visited using a bitmask array and atomic OR
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_points: input data points (float)
//         d_mask: output bitmask array (char)
//         num_points: number of points (int)
// bounds: num_points > 0, grid and block sizes are multiples of 32
// launch: gridDim.x = ceil(num_points / 32), blockDim.x = 32

extern "C" __global__ void kernel_entry(const float* d_points, char* d_mask, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_points) {
        // Mark point as visited
        d_mask[idx] = 1;  // Removed atomicOr and replaced with non-atomic write
    }
}
