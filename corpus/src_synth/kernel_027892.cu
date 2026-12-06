// task: Surround sound upmixing filter (stereo to 5.1, `float`, shared memory for matrices)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void apply_filter(float* matrix, float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 6) return; // Bounds check for output channels

    float sum = 0.0f;
    for (int i = 0; i < 2; ++i) {
        sum += matrix[idx * 2 + i] * input[i];
    }
    output[idx] = sum; // Original line
}

extern "C" __global__ void kernel_entry(float* input_l, float* input_r, float* output_51) {
    extern __shared__ float filters[];

    // Load filters into shared memory
    int idx = threadIdx.x;
    if (idx < 12) { // Assuming a fixed filter size of 6x2 for now
        filters[idx] = idx < 6 ? input_l[idx * 2 + 0] : input_r[idx * 2 - 6];
    }
    __syncthreads();

    // Apply filters to each output channel
    apply_filter(filters, input_l, output_51);
}
