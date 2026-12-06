// task: Calculate min projection along Z-axis for 3D volume (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   volume: pointer to input 3D volume data, dims: dimensions of the volume (width, height, depth), out: output array for min projections along Z-axis
// bounds: volume is a valid 3D array with dimensions width x height x depth, out is an array of size height x width
// launch: one block per pixel, grid stride loop

__device__ float min_project(float* volume, int width, int height, int depth, int x, int y) {
    float min_val = __FLT_MAX__;
    for (int z = 0; z <= depth; ++z) { // Change to <= depth
        float val = volume[(y * width + x) * depth + z]; // No change here
        if (val < min_val) {
            min_val = val;
        }
    }
    return min_val;
}

extern "C" __global__ void kernel_entry(float* volume, int width, int height, int depth, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float min_proj = min_project(volume, width, height, depth, x, y);
    out[y * width + x] = min_proj;
}
