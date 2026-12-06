// task: Apply 3x3 Gaussian blur to float image with a cudaChannelFormatDesc specified texture
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_data - input image data, width - image width, height - image height, output_data - output image data, texture_id - CUDA texture object ID for input image
// bounds: width and height must be positive integers, img_data and output_data must point to valid memory locations
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* img_data, int width, int height, float* output_data, cudaTextureObject_t texture_id) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_image[3][3];

    // Load image data into shared memory
    for (int i = 0; i < 3; ++i) {
        int idx = y * width + x;
        for (int j = -1; j <= 1; ++j) {
            int nx = max(0, min(width - 1, x + j));
            shared_image[i][j + 1] = tex2D<float4>(texture_id, nx, idx).x;
        }
    }

    __syncthreads();

    // Apply Gaussian blur
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared_image[i + 1][j + 1] * (1.0f / 9.0f);
        }
    }

    // Write result to output
    int out_idx = y * width + x;
    output_data[out_idx] = sum;
}
