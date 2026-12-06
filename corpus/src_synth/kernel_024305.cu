// task: Bicubic 2D image interpolation (float) into a `__shared__` memory buffer
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float bicubic_interpolate(float* input, int width, int height, float x, float y) {
    const int ix = __float2int_rz(x);
    const int iy = __float2int_rz(y);
    const float dx = x - ix;
    const float dy = y - iy;

    float v00 = input[(iy + 1) * width + (ix + 1)];
    float v01 = input[iy * width + (ix + 1)];
    float v02 = input[(iy - 1) * width + (ix + 1)];
    float v03 = input[(iy - 2) * width + (ix + 1)];

    float v10 = input[(iy + 1) * width + ix];
    float v11 = input[iy * width + ix];
    float v12 = input[(iy - 1) * width + ix];
    float v13 = input[(iy - 2) * width + ix];

    float v20 = input[(iy + 1) * width + (ix - 1)];
    float v21 = input[iy * width + (ix - 1)];
    float v22 = input[(iy - 1) * width + (ix - 1)];
    float v23 = input[(iy - 2) * width + (ix - 1)];

    float v30 = input[(iy + 1) * width + (ix - 2)];
    float v31 = input[iy * width + (ix - 2)];
    float v32 = input[(iy - 1) * width + (ix - 2)];
    float v33 = input[(iy - 2) * width + (ix - 2)];

    return (
        v00 * (-dx * dx * dx / 6 + dx * dx / 2) +
        v10 * (dx * dx * dx / 2 - 5 * dx * dx / 2 + 2) +
        v20 * (-dx * dx * dx / 3 + dx * dx / 2 - dx / 6) +
        v30 * (dx * dx * dx / 6 - dx * dx / 2 + dx / 2)
    ) *
    (
        v00 * (-dy * dy * dy / 6 + dy * dy / 2) +
        v01 * (dy * dy * dy / 2 - 5 * dy * dy / 2 + 2) +
        v02 * (-dy * dy * dy / 3 + dy * dy / 2 - dy / 6) +
        v03 * (dy * dy * dy / 6 - dy * dy / 2 + dy / 2)
    );
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float scale_factor, int out_width, int out_height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= out_width && idy < out_height) { // Out-of-bounds write vulnerability
        const float x = (float)idx / scale_factor;
        const float y = (float)idy / scale_factor;

        output[idy * out_width + idx] = bicubic_interpolate(input, width, height, x, y);
    }
}
