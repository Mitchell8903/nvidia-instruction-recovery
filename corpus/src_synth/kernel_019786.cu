// task: Compute inverse depth for a set of points (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   depth_ptr - pointer to input depth data (float)
// bounds: grid_size * block_size <= number_of_points
// launch: 1D grid, 1D block
extern "C" __global__ void kernel_entry(float* depth_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Change to out-of-bounds read
        float depth = depth_ptr[idx];      // Shifted index by +1
        if (depth > 0.0f) {
            depth_ptr[idx] = 1.0f / depth;
        }
    }
}
