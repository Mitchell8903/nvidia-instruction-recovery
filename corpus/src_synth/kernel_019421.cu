// task: Fast bilateral filter for cost aggregation (float, 5x5 window, shared memory, precomputed weights)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: Input image data, weights: Precomputed weight table, output: Output image data
// bounds: input is width x height, weights is 25 elements
// launch: grid (height/32 + 1) x (width/32 + 1), block 32x32

extern "C" __global__ void kernel_entry(float* input, float* weights, float* output, int width, int height) {
    __shared__ float shared[32][32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        shared[threadIdx.y][threadIdx.x] = input[idx];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int ix = x + j;
            int iy = y + i;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                int weightIdx = (i + 2) * 5 + (j + 2);
                sum += shared[threadIdx.y + i][threadIdx.x + j] * weights[weightIdx];
            }
        }
    }

    if (x < width && y < height) {
        output[y * width + x] = sum;
    }
}
