// task: Compute weighted average for structure tensor (Gaussian weights, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data, weight: pointer to Gaussian weights, output: pointer to output data, width: width of the input data, height: height of the input data
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid size (width/32 + 1) x (height/32 + 1), block size 32x32

extern "C" __global__ void kernel_entry(float* input, float* weight, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_input[32][32];
    __shared__ float s_weight[32][32];

    s_input[threadIdx.y][threadIdx.x] = 0.0f;
    s_weight[threadIdx.y][threadIdx.x] = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        int x_off = x + i;
        if (x_off >= width || x_off < 0) continue;

        for (int j = -1; j <= 1; ++j) {
            int y_off = y + j;
            if (y_off >= height || y_off < 0) continue;

            s_input[threadIdx.y][threadIdx.x] += input[y_off * width + x_off];
            s_weight[threadIdx.y][threadIdx.x] += weight[j * 3 + i];
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int x_off = x + i;
        if (x_off >= width || x_off < 0) continue;

        for (int j = -1; j <= 1; ++j) {
            int y_off = y + j;
            if (y_off >= height || y_off < 0) continue;

            sum += s_input[threadIdx.y][threadIdx.x] * s_weight[threadIdx.y][threadIdx.x];
        }
    }

    output[y * width + x + 1] = sum / s_weight[threadIdx.y][threadIdx.x]; // OOB write
}
