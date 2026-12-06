// task: Room acoustic parameter estimation using evolutionary algorithms (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* output,
    const float* input,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float shared[16][16];
    int sX = threadIdx.x & 0xF;
    int sY = threadIdx.y & 0xF;

    // Load data into shared memory
    shared[sX][sY] = input[y * width + x];
    if (threadIdx.x < 8) __syncthreads();

    // Perform some operation (example: average)
    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = sX + i;
            int iy = sY + j;
            if (ix >= 0 && ix < 16 && iy >= 0 && iy < 16) {
                sum += shared[ix][iy];
            }
        }
    }

    // Store result back to global memory
    output[y * width + x] = sum / 9.0f;
}
