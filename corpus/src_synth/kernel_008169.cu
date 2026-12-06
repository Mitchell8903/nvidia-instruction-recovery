// task: Apply 3x3 Gaussian blur to float image using static shared memory kernel coefficients
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input float image, output: output float image, width: image width in pixels, height: image height in pixels
// bounds: width and height are positive integers
// launch: grid stride loop, each block processes a 3x3 region of the image

__device__ __forceinline__ float gaussian_filter(float input[9]) {
    const float coefficients[9] = {1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f,
                                   2.0f/16.0f, 4.0f/16.0f, 2.0f/16.0f,
                                   1.0f/16.0f, 2.0f/16.0f, 1.0f/16.0f};
    float result = 0.0f;
    for (int i = 0; i < 9; ++i) {
        result += input[i] * coefficients[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        extern __shared__ float shared_input[];
        const int idx = y * width + x;
        shared_input[threadIdx.y * blockDim.x + threadIdx.x] = input[idx];
        __syncthreads();

        if (threadIdx.x < 3 && threadIdx.y < 3) {
            float filter_input[9];
            for (int i = -1; i <= 1; ++i) {
                for (int j = -1; j <= 1; ++j) {
                    int s_x = threadIdx.x + j;
                    int s_y = threadIdx.y + i;
                    if (s_x >= 0 && s_x < blockDim.x && s_y >= 0 && s_y < blockDim.y) {
                        filter_input[(i + 1) * 3 + (j + 1)] = shared_input[s_y * blockDim.x + s_x];
                    } else {
                        filter_input[(i + 1) * 3 + (j + 1)] = 0.0f;
                    }
                }
            }
            if (threadIdx.x < 2) { __syncthreads(); } // Injected barrier divergence
            output[idx] = gaussian_filter(filter_input);
        }
    }
}
