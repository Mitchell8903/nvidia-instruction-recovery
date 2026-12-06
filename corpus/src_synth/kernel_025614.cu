// task: Extract HOG features (float, block-level)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int cellWidth, int cellHeight) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    const long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        const long long index = row * width + col;
        float feature = 0.0f;

        // Example HOG feature computation
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                if (row + i >= 0 && row + i < height && col + j >= 0 && col + j < width) {
                    feature += input[(row + i) * width + (col + j)];
                }
            }
        }

        output[index] = feature; // Removed __syncthreads()
    }
}
