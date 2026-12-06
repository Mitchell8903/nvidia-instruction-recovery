// task: Compute 40 Mel filter bank energies with pre-emphasis on filter bands (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define NUM_FILTERS 40

__device__ float pre_emphasize(float x, float prev_x) {
    return x - 0.97f * prev_x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int num_samples) {
    __shared__ float shared_input[256];
    __shared__ float shared_output[NUM_FILTERS];

    int tid = threadIdx.x;
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_tid < num_samples) {
        shared_input[tid] = pre_emphasize(input[global_tid], (tid > 0) ? input[global_tid - 1] : 0.0f);
        // Removed __syncthreads()
    } else {
        shared_input[tid] = 0.0f;
    }

    float filter_coeffs[NUM_FILTERS] = {/* coefficients here */};
    float sum = 0.0f;

    for (int i = 0; i < NUM_FILTERS; ++i) {
        if (global_tid >= i * num_samples / NUM_FILTERS && global_tid < (i + 1) * num_samples / NUM_FILTERS) {
            int band_index = (global_tid - i * num_samples / NUM_FILTERS) % num_samples;
            sum += filter_coeffs[i] * shared_input[band_index];
        }
    }

    if (tid < NUM_FILTERS) {
        output[tid] = sum;
    }
}
