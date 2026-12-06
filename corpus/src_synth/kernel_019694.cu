// task: Apply Gaussian blur (sigma=0.8, 3x3 kernel) to half image, shared memory tiled.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_input: input image, w_in: width of input, h_in: height of input, d_output: output image
// bounds: (x,y) in [0:w_in/2-1, 0:h_in-1]
// launch: gridDim.x = ceil(w_in / 32), blockDim.x = 32, gridDim.y = h_in, blockDim.y = 1

__device__ float gaussian(float x, float y, float sigma) {
    return (1.0f / (2 * M_PI * sigma * sigma)) * exp(-(x * x + y * y) / (2 * sigma * sigma));
}

extern "C" __global__ void kernel_entry(char* d_input, int w_in, int h_in, char* d_output) {
    __shared__ float shared[3][3];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w_in / 2 && y < h_in) {
        float sum = 0.0f;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int idx = ((y + i) * w_in + x + j);
                if (idx >= 0 && idx < w_in * h_in) {
                    sum += gaussian(i, j, 0.8f) * static_cast<float>(d_input[idx]);
                }
            }
        }
        shared[threadIdx.y][threadIdx.x] = sum;
    }

    // Removed __syncthreads() to introduce WAR race
    if (x < w_in / 2 && y < h_in) {
        int idx_out = (y * w_in + x);
        d_output[idx_out] = static_cast<char>(shared[threadIdx.y][threadIdx.x]);
    }
}
