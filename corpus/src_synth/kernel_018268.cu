// task: Compute multi-scale Harris corner response (float32, N scales, batched)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_image: pointer to the input image data, scales: number of scales, output_responses: pointer to the output Harris corner responses
// bounds: input_image is a 3D array [batch_size, height, width], scales is a positive integer, output_responses is a 2D array [batch_size, scales]
// launch: gridDim.x = batch_size * scales, blockDim.x = 1

__device__ float compute_corner_response(float* image, int width, int height, int scale) {
    // Implement Harris corner response calculation here
    // Example:
    float Ix = 0.0f;
    float Iy = 0.0f;
    float Ixx = 0.0f;
    float Ixy = 0.0f;
    float Iyy = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int x = blockIdx.x * blockDim.x + threadIdx.x + scale * i;
            int y = blockIdx.y + scale * j;

            if (x >= 0 && x < width && y >= 0 && y < height) {
                float pixel = image[y * width + x];
                Ix += pixel * i;
                Iy += pixel * j;
                Ixx += i * i * pixel;
                Ixy += i * j * pixel;
                Iyy += j * j * pixel;
            }
        }
    }

    return (Ixx * Iyy - Ixy * Ixy) - 0.06f * (Ixx + Iyy) * (Ixx + Iyy);
}

extern "C" __global__ void kernel_entry(float* input_image, int batch_size, int width, int height, int scales, float* output_responses) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * scales) return;

    int batch = idx / scales;
    int scale_idx = idx % scales;
    int x = (blockIdx.y * blockDim.y + threadIdx.y) % width;
    int y = (blockIdx.z * blockDim.z + threadIdx.z) / scales;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float response = compute_corner_response(input_image + batch * width * height, width, height, scale_idx);
    output_responses[batch * scales + scale_idx] = response; // Remove __syncthreads()
}
