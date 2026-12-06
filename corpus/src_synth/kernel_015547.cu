// task: Interpolate `float` land use categories to model grid cells.
// injection_type: safe

#include <cuda_runtime.h>

// args:   `input` - input grid of land use categories (float)
//         `output` - output interpolated grid (float)
//         `width` - width of the input/output grids
//         `height` - height of the input/output grids
// launch: 1D launch configuration, where blockIdx.x is the index of the grid cell to interpolate

__device__ float interpolate(float a, float b, float t) {
    return (1.0f - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        float tl = input[(y - 1) * width + (x - 1)];
        float tr = input[(y - 1) * width + x];
        float bl = input[y * width + (x - 1)];
        float br = input[y * width + x];

        float t = interpolate(tl, tr, (float)x / width);
        float b = interpolate(bl, br, (float)x / width);

        output[idx] = interpolate(t, b, (float)y / height);
    }
}
