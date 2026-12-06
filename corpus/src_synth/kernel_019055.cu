// task: Upsample flow field and add residual flow (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_flow: input flow field [w*h*2], output_flow: upsampled and added flow field [uw*uh*2], w: width, h: height, uw: upsampled width, uh: upsampled height, scale_factor: upscaling factor
// bounds: 0 <= x < w, 0 <= y < h, scale_factor is a power of 2 for simplicity
// launch: gridDim.x = (w + blockDim.x - 1) / blockDim.x, gridDim.y = (h + blockDim.y - 1) / blockDim.y, blockDim.x * blockDim.y >= min(uw, uh), shared memory size as needed

__device__ float bilinear_interpolate(float* data, int w, int h, float x, float y) {
    int ix0 = static_cast<int>(x);
    int iy0 = static_cast<int>(y);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    if (ix1 >= w) ix1 = w - 1;
    if (iy1 >= h) iy1 = h - 1;

    float x0 = static_cast<float>(ix0);
    float y0 = static_cast<float>(iy0);

    float fx = x - x0;
    float fy = y - y0;

    float c00 = data[iy0 * w + ix0];
    float c01 = data[iy0 * w + ix1];
    float c10 = data[iy1 * w + ix0];
    float c11 = data[iy1 * w + ix1];

    return (1.0f - fx) * ((1.0f - fy) * c00 + fy * c10) + fx * ((1.0f - fy) * c01 + fy * c11);
}

extern "C" __global__ void kernel_entry(float* input_flow, float* output_flow, int w, int h, int uw, int uh, float scale_factor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= uw || y >= uh) return;

    const float scaled_x = static_cast<float>(x) / scale_factor;
    const float scaled_y = static_cast<float>(y) / scale_factor;

    output_flow[y * uh * 2 + x * 2] = bilinear_interpolate(input_flow, w, h, scaled_x, scaled_y);
    // Removed __syncthreads() here
    output_flow[y * uh * 2 + x * 2 + 1] = bilinear_interpolate(input_flow + h * 2, w, h, scaled_x, scaled_y);
}
