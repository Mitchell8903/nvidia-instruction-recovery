// task: Apply perspective transformation `float` out-of-place using texture memory (bilinear)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, const float* transform, float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    // Compute the transformed coordinates
    float tx = transform[0] * x + transform[1] * y + transform[2];
    float ty = transform[3] * x + transform[4] * y + transform[5];

    // Clamp the transformed coordinates to the image bounds
    int ix = __float2int_rd(tx);
    int iy = __float2int_rd(ty);

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        output[idx] = input[idx]; // Identity transformation for out-of-bounds
        return;
    }

    // Compute the fractional parts for bilinear interpolation
    float fx = tx - ix;
    float fy = ty - iy;

    // Fetch the surrounding pixels
    float p00 = __ldg(input + iy * width + ix);
    float p10 = __ldg(input + iy * width + (ix + 1));
    float p01 = __ldg(input + (iy + 1) * width + ix);
    float p11 = __ldg(input + (iy + 1) * width + (ix + 1));

    // Perform bilinear interpolation
    float q0 = p00 * (1 - fx) + p10 * fx;
    float q1 = p01 * (1 - fx) + p11 * fx;

    output[idx] = q0 * (1 - fy) + q1 * fy; // Original line
}
