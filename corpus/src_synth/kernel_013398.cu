// task: Calculate 2D image texture features (e.g., Haralick features) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[16][16];

    // Load data into shared memory
    const int sX = threadIdx.x;
    const int sY = threadIdx.y;
    shared[sY][sX] = (x + sX < width && y + sY < height) ? input[(y + sY) * width + (x + sX)] : 0.0f;

    __syncthreads();

    // Calculate Haralick features
    float sumCooccurrence[16][16] = {0.0f};
    for (int i = -sX; i <= 15 - sX; ++i) {
        for (int j = -sY; j <= 15 - sY; ++j) {
            int idxI = (x + sX + i + width) % width;
            int idxJ = (y + sY + j + height) % height;
            sumCooccurrence[i + 8][j + 8] += shared[sY][sX] == input[idxJ * width + idxI + 1]; // Injected out-of-bounds read
        }
    }

    __syncthreads();

    // Output the result
    output[y * width + x] = sumCooccurrence[8][8]; // Example feature, replace with actual Haralick computation
}
