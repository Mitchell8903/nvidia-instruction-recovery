// task: Fused 3x3 Laplacian filter and sign determination for float image
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image: input image data, out_image: output image data
// bounds: in_image is width x height, out_image is width x height
// launch: grid-stride loop with block size (16, 16)

__device__ float laplacian3x3(float* image, int width, int height, long long x, long long y) {
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                sum += image[(y + j) * width + (x + i)] * ((i == 0 && j == 0) ? -4.0f : 1.0f);
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* in_image, float* out_image, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_image[17][17];
    shared_image[threadIdx.y + 8][threadIdx.x + 8] = in_image[y * width + x];
    __syncthreads();

    float laplacian_value = laplacian3x3(&shared_image[0][0], 17, 17, threadIdx.x + 8, threadIdx.y + 8);
    out_image[y * width + x] = (laplacian_value > 0.0f) ? 1.0f : -1.0f;
}
