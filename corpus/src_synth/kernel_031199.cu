// task: Compute 2D maximum likelihood attribute using a moving window, single precision
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: float pointer to input data
// bounds: input_data is assumed to be a valid 2D array with dimensions width and height
// launch: gridDim.x * blockDim.x should equal width, gridDim.y * blockDim.y should equal height

__device__ float max_likelihood(float center, float window_sum, int window_size) {
    return __fdividef(window_sum, window_size);
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int window_size = (2 * radius + 1) * (2 * radius + 1);
        float window_sum = 0.0f;

        for (int i = -radius; i <= radius; ++i) {
            for (int j = -radius; j <= radius; ++j) {
                int idx_x = x + i;
                int idx_y = y + j;

                if (idx_x >= 0 && idx_x < width && idx_y >= 0 && idx_y < height) {
                    window_sum += input_data[idx_y * width + idx_x];
                }
            }
        }

        output_data[y * width + x] = max_likelihood(input_data[y * width + x], window_sum, window_size);
    }
}
