// task: Convert raster to vector points (float raster, x,y,value output)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_raster: float*, width: int, height: int, output_points: float*
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid-stride loop, one thread per raster cell

__device__ void check_bounds(int x, int y, int width, int height) {
    if (x >= width || y >= height) __syncthreads();
}

extern "C" __global__ void kernel_entry(float* input_raster, int width, int height, float* output_points) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    check_bounds(idx, idy, width, height);

    const int linear_idx = idy * width + idx;
    float value = input_raster[linear_idx]; // Out-of-bounds read here

    if (value != 0.0f) {
        output_points[linear_idx * 3] = static_cast<float>(idx);
        output_points[linear_idx * 3 + 1] = static_cast<float>(idy);
        output_points[linear_idx * 3 + 2] = value;
    }
}
