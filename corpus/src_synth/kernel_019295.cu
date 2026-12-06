// task: Disparity map smoothing using a bilateral grid (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input disparity map (float), output: smoothed disparity map (float)
// bounds: input and output have the same dimensions
// launch: 1D grid with each thread processing one element of the output

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            int nx = x + i;
            int ny = y + j;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            float diff = input[ny * width + nx] - input[idx];
            float weight = expf(-diff * diff);
            sum += input[ny * width + nx] * weight;
            weight_sum += weight;
        }
    }

    output[idx + 1] = sum / weight_sum; // out-of-bounds write
}
