// task: Mean shift kernel density estimation using `shared` memory for local window (`float` output)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    int count = 0;

    __shared__ float shared_input[16][16];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= width || ny >= height) {
                shared_input[i+1][j+1] = 0.0f;
            } else {
                shared_input[i+1][j+1] = input[ny * width + nx];
            }
        }
    }

    __syncthreads();

    // Compute mean shift
    for (int i = -1; i <= 2; ++i) {  // Shift index by +1
        for (int j = -1; j <= 2; ++j) {
            sum += shared_input[i+1][j+1];
            count++;
        }
    }

    output[y * width + x] = sum / count;
}
