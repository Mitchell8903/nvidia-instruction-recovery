// task: Correct DC offset in 8x8 blocks post-decompression by re-centering (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float computeDCOffset(float* block, int size) {
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum += block[i];
    }
    return sum / static_cast<float>(size);
}

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    const int blockWidth = 8;
    const int blockHeight = 8;
    const long long bx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long by = blockIdx.y * blockDim.y + threadIdx.y;

    if (bx >= width || by >= height) return;

    float block[blockWidth * blockHeight];
    for (int i = 0; i < blockHeight; ++i) {
        for (int j = 0; j < blockWidth; ++j) {
            const int index = (by + i) * width + (bx + j);
            block[i * blockWidth + j] = static_cast<float>(input[index]);
        }
    }

    float dcOffset = computeDCOffset(block, blockWidth * blockHeight);
    for (int i = 0; i < blockHeight; ++i) {
        for (int j = 0; j < blockWidth; ++j) {
            const int index = (by + i) * width + (bx + j);
            output[index] = static_cast<char>(block[i * blockWidth + j]); // WAW race: removed atomic
        }
    }
}
