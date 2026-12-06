// task: Compute variance of 8x8 LL subband for wHash and binarize using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input, 
    float* __restrict__ output,
    int width, 
    int height) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    extern __shared__ float shared[];

    // Load data into shared memory
    int row = idy * 8;
    int col = idx * 8;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int globalIdx = (row + i) * width + (col + j);
            shared[i * 8 + j] = input[globalIdx];
        }
    }

    __syncthreads();

    // Compute variance
    float sum = 0.0f;
    float mean = 0.0f;
    for (int i = 0; i < 64; ++i) {
        sum += shared[i];
    }
    mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; ++i) {
        var += (shared[i] - mean) * (shared[i] - mean);
    }
    var /= 64.0f;

    // Binarize using shared memory
    float threshold = var * 0.5f;
    for (int i = 0; i < 64; ++i) {
        output[idy * width + idx] = (shared[i] > threshold) ? 1.0f : 0.0f; // WAW race here
    }
}
