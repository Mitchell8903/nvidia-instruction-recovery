// task: Grid sampling (bilinear interpolation at arbitrary grid points), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float bilinear_interpolation(float* data, int width, int height, float x, float y) {
    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = min(x0 + 1, width - 1);
    int y1 = min(y0 + 1, height - 1);

    float dx = x - x0;
    float dy = y - y0;

    float v00 = data[y0 * width + x0];
    float v01 = data[y1 * width + x0]; // Out-of-bounds read here
    float v10 = data[y0 * width + x1];
    float v11 = data[y1 * width + x1];

    return (1 - dx) * ((1 - dy) * v00 + dy * v10) + dx * ((1 - dy) * v01 + dy * v11);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int num_samples, float* sample_coords) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_samples) {
        float x = sample_coords[idx * 2];
        float y = sample_coords[idx * 2 + 1];

        output[idx] = bilinear_interpolation(input, width, height, x, y);
    }
}
