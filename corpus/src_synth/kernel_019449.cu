// task: Weighted median filter for disparity (int16, 3x3 window, intensity weights)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_disparity: input disparity map, 2D int16_t
//         d_weights: input intensity weights, 2D float
//         d_output: output disparity map, 2D int16_t
// bounds: grid.x = width/2, grid.y = height; block.x = 2, block.y = 2
// launch: (width+3)/2 * (height+3)/2, (2, 2), 0

__device__ int16_t weighted_median(int16_t* disparity, float* weights, int x, int y) {
    __shared__ int16_t s_disparity[9];
    __shared__ float s_weights[9];

    // Load data into shared memory
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            int idx = (y + i - 1) * 2 + (x + j - 1);
            s_disparity[i * 3 + j] = disparity[idx];
            s_weights[i * 3 + j] = weights[idx];
        }
    }

    __syncthreads();

    // Sort elements by value
    if (threadIdx.x < 3) { // Introduce divergence at the barrier
        for (int i = 0; i < 9; ++i) {
            for (int j = i + 1; j < 9; ++j) {
                if (s_disparity[i] > s_disparity[j]) {
                    int16_t tmp_d = s_disparity[i];
                    float tmp_w = s_weights[i];
                    s_disparity[i] = s_disparity[j];
                    s_weights[i] = s_weights[j];
                    s_disparity[j] = tmp_d;
                    s_weights[j] = tmp_w;
                }
            }
        }
    }

    __syncthreads();

    // Find weighted median
    float cum_weight = 0.0f;
    for (int i = 0; i < 9; ++i) {
        cum_weight += s_weights[i];
        if (cum_weight >= 1.5f) {
            return s_disparity[i];
        }
    }

    return s_disparity[4]; // Fallback in case of precision issues
}

extern "C" __global__ void kernel_entry(const int16_t* d_disparity, const float* d_weights, int16_t* d_output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        int16_t result = weighted_median((int16_t*)d_disparity, (float*)d_weights, 2 * x - 1, 2 * y - 1);
        d_output[idx] = result;
    }
}
