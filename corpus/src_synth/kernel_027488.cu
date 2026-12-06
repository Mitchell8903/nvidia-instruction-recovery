// task: Fused YUV to YCbCr conversion (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   yuv_data: pointer to input YUV data in float format (Y, U, V interleaved)
//         output_data: pointer to output CbCr data in float format (Cb, Cr interleaved)
//         width: width of the image in pixels
//         height: height of the image in pixels
// bounds: width and height are positive integers
// launch: 1D block size (blockDim.x) must be a multiple of 2

extern "C" __global__ void kernel_entry(float* yuv_data, float* output_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int y_index = y * width + x;
    int uv_index = y_index / 2;

    float y_val = yuv_data[y_index];
    float u_val = yuv_data[uv_index + width * height];
    float v_val = yuv_data[uv_index + width * height];

    float cb = (1.402f * (v_val - 0.5f) + 0.5f);
    float cr = (-0.34414f * (u_val - 0.5f) - 0.71414f * (v_val - 0.5f) + 0.5f);

    output_data[uv_index + width * height] = cr; // Removed __syncthreads()
    output_data[y_index] = cb;
}
