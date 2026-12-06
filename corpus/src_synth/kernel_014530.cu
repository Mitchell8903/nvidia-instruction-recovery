// task: Compute peak absolute value of 2D wavelet coefficients per subband (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data in global memory, dimensions: width and height, subbands: number of subbands
// bounds: width and height must be multiples of 2^n for some n
// launch: gridDim.x * blockDim.x should equal the total number of subbands
extern "C" __global__ void kernel_entry(float* input, int width, int height, int subbands) {
    int subband_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (subband_idx >= subbands) return;

    int subwidth = width / 2;
    int subheight = height / 2;
    int row = subband_idx % subheight;
    int col = subband_idx / subheight;

    float max_abs_value = 0.0f;
    for (int r = row * 2; r < row * 2 + 2; ++r) {
        for (int c = col * 2; c < col * 2 + 2; ++c) {
            int index = r * width + c;
            float value = input[index];
            max_abs_value = fmaxf(fabsf(value), max_abs_value);
        }
    }

    __shared__ float shared_max[32];
    int shared_idx = threadIdx.x % 32;
    if (threadIdx.x < 32) {
        shared_max[shared_idx] = max_abs_value;
    }
    // Removed __syncthreads() here

    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_max[shared_idx] = fmaxf(shared_max[shared_idx], shared_max[shared_idx + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int global_index = subband_idx * 32;
        if (global_index < subbands) {
            input[global_index] = shared_max[0];
        }
    }
}
