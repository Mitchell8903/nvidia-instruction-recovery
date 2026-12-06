// task: Bilinear 2D image interpolation for rectification from a perspective transform (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, width_in: input image width, height_in: input image height, width_out: output image width, height_out: output image height, transform: 8x8 perspective transformation matrix
// bounds: width_in and height_in must be positive integers. width_out and height_out must be positive integers. src and dst must point to valid memory of size (width_in * height_in) * sizeof(float) and (width_out * height_out) * sizeof(float), respectively. transform must point to a valid memory of size 64 * sizeof(float).
// launch: gridDim.x = ceil(width_out / blockDim.x), gridDim.y = ceil(height_out / blockDim.y), blockDim.x = block width, blockDim.y = block height
extern "C" __global__ void kernel_entry(
    const float* src,
    float* dst,
    int width_in,
    int height_in,
    int width_out,
    int height_out,
    const float* transform
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width_out || y >= height_out) return;

    float u = 0.0f, v = 0.0f;

    // Apply perspective transformation
    u = ((float)x * transform[0] + (float)y * transform[1] + transform[2]) / ((float)x * transform[6] + (float)y * transform[7] + 1.0f);
    v = ((float)x * transform[3] + (float)y * transform[4] + transform[5]) / ((float)x * transform[6] + (float)y * transform[7] + 1.0f);

    // Bilinear interpolation
    int x1 = floor(u), y1 = floor(v);
    float u_f = u - x1, v_f = v - y1;

    // Bounds check for src indices
    if (x1 < 0 || x1 >= width_in - 1 || y1 < 0 || y1 >= height_in - 1) {
        dst[y * width_out + x] = 0.0f;
        return;
    }

    float q11 = src[(y1 * width_in + x1) * 4];
    float q12 = src[(y1 * width_in + (x1 + 1)) * 4];
    float q21 = src[((y1 + 1) * width_in + x1) * 4];
    float q22 = src[((y1 + 1) * width_in + (x1 + 1)) * 4];

    __syncthreads(); // Introduce barrier divergence

    dst[y * width_out + x] = (
        (1.0f - u_f) * (1.0f - v_f) * q11 +
        (u_f) * (1.0f - v_f) * q12 +
        (1.0f - u_f) * (v_f) * q21 +
        (u_f) * (v_f) * q22
    );
}
