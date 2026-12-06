// task: Affine transformation with precomputed matrix `float` out-of-place using texture memory (bilinear)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_data: input data in global memory, output_data: output data in global memory, transform_matrix: 4x3 transformation matrix, width: width of the image, height: height of the image
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* src_data, float* output_data, const float* transform_matrix, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_matrix[12];
    if (threadIdx.x < 4 && threadIdx.y < 3) {
        shared_matrix[threadIdx.x * 3 + threadIdx.y] = transform_matrix[threadIdx.x * 3 + threadIdx.y];
    }
    // Removed the __syncthreads() here to introduce a WAR race

    float src_x = x - 0.5f;
    float src_y = y - 0.5f;

    float transformed_x = src_x * shared_matrix[0] + src_y * shared_matrix[1] + shared_matrix[2];
    float transformed_y = src_x * shared_matrix[3] + src_y * shared_matrix[4] + shared_matrix[5];

    transformed_x += 0.5f;
    transformed_y += 0.5f;

    if (transformed_x < 0 || transformed_x >= width - 1 || transformed_y < 0 || transformed_y >= height - 1) {
        output_data[y * width + x] = 0.0f;
        return;
    }

    int x1 = floor(transformed_x);
    int y1 = floor(transformed_y);
    float dx = transformed_x - x1;
    float dy = transformed_y - y1;

    // Removed the __syncthreads() here to introduce a WAR race
    float v00 = src_data[y1 * width + x1];
    float v01 = src_data[y1 * width + (x1 + 1)];
    float v10 = src_data[(y1 + 1) * width + x1];
    float v11 = src_data[(y1 + 1) * width + (x1 + 1)];

    output_data[y * width + x] = v00 * (1 - dx) * (1 - dy) + v01 * dx * (1 - dy) + v10 * (1 - dx) * dy + v11 * dx * dy;
}
