// task: Bilateral filter for flow field smoothing (float, spatial and range sigma)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height, 
    float spatial_sigma, 
    float range_sigma) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    int idx = y * width + x;
    float center_value = input[idx];

    float sum_weight = 0.0f;
    float sum_filtered_value = 0.0f;

    __shared__ float shared_input[16][16];
    
    int row_offset = (blockIdx.y * blockDim.y + threadIdx.y) - (blockDim.y / 2);
    int col_offset = (blockIdx.x * blockDim.x + threadIdx.x) - (blockDim.x / 2);

    // Load data into shared memory
    if (row_offset >= 0 && row_offset < height && col_offset >= 0 && col_offset < width) {
        shared_input[threadIdx.y][threadIdx.x] = input[row_offset * width + col_offset];
    } else {
        shared_input[threadIdx.y][threadIdx.x] = center_value;
    }

    __syncthreads();

    for (int i = -blockDim.y / 2; i <= blockDim.y / 2; ++i) {
        for (int j = -blockDim.x / 2; j <= blockDim.x / 2; ++j) {
            int row = row_offset + i;
            int col = col_offset + j;

            if (row >= 0 && row < height && col >= 0 && col < width) {
                float value = shared_input[threadIdx.y + i][threadIdx.x + j]; // OOB read here
                float distance = sqrtf((i * i) + (j * j));
                float range_diff = fabs(center_value - value);
                float weight = exp(-(distance * distance / (2.0f * spatial_sigma * spatial_sigma)) - 
                                   (range_diff * range_diff / (2.0f * range_sigma * range_sigma)));
                sum_weight += weight;
                sum_filtered_value += weight * value;
            }
        }
    }

    __syncthreads();

    output[idx] = sum_filtered_value / sum_weight;
}
