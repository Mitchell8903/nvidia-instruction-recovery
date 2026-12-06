// task: Compute distance to obstacles using GPU texture cache for 3D SDF (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sdf_data: pointer to 3D SDF data, dimensions: width, height, depth
// bounds: sdf_data is a 3D array with dimensions [width][height][depth]
// launch: gridDim.x * blockDim.x should be equal to width, and similar for y and z

extern "C" __global__ void kernel_entry(float* sdf_data, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    float sdf_value = sdf_data[z * width * height + y * width + x];
    // Perform distance computation using sdf_value
    sdf_data[z * width * height + y * width + x] = sdf_value;  // Out-of-bounds write
}
