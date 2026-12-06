// task: ART update, float, using `__ldg` for fast constant memory access
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, const float* art, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * width + x;

    __shared__ float shared_art[16][16];

    // Load art data into shared memory
    for (int i = 0; i < 16 && y + i < height; ++i) {
        for (int j = 0; j < 16 && x + j < width; ++j) {
            shared_art[i][j] = __ldg(&art[(y + i) * width + (x + j)]);
        }
    }

    // Remove the sync here
    // __syncthreads();

    // Perform ART update
    output[idx] = input[idx] * shared_art[y % 16][x % 16];

    __syncthreads();
}
