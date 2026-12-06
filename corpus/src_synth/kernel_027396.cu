// task: Perform Deblocking filter using shared memory for block pixel access (float, loop over boundaries)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[16][16];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int sx = x + i;
            int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[i+1][j+1] = input[sy * width + sx];
            } else {
                shared[i+1][j+1] = 0.0f; // Boundary condition
            }
        }
    }

    __syncthreads();

    // Apply deblocking filter (simple average for example)
    float sum = 0.0f;
    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            sum += shared[i+1][j+1];
            count++;
        }
    }

    output[y * width + x] = sum / count;
}
