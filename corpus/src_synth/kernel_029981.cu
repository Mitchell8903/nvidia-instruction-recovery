// task: Initialize a 2D uniform grid for point location (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   width - Width of the grid in points
// bounds: width > 0
// launch: width * height must fit into shared memory
extern "C" __global__ void kernel_entry(int width, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= width && y <= width) {  // Remove bounds check
        float loc_x = static_cast<float>(x) / width;
        float loc_y = static_cast<float>(y) / width;
        out[y * width + x] = loc_x * loc_y;  // Unchanged access
    }
}
