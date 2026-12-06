// task: 2D Anisotropic TTI FDM 5-point stencil, single precision
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calc_stencil(float* data, int x, int y, int width) {
    return (data[(y - 1) * width + (x - 1)] +
            data[(y - 1) * width + x] +
            data[(y - 1) * width + (x + 1)] +
            data[y * width + (x - 1)] +
            data[y * width + (x + 1)]) / 5.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= width - 1 || y < 2 || y >= height - 1) { // Change bounds check to introduce OOB read
        return;
    }

    float result = calc_stencil(input, x, y, width);
    output[y * width + x] = result;
}
