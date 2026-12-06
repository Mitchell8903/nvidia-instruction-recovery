// task: Apply 80-channel Mel filter bank to half power spectrum with warp-level reduction for each filter
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to half power spectrum, size: size of the half power spectrum, filters: pointer to Mel filter bank coefficients, num_filters: number of filters in the Mel filter bank, output: pointer to the output array where results will be stored
// bounds: input size is a multiple of warp size, num_filters is a positive integer
// launch: grid stride loop, each block processes one filter

__device__ float apply_filter(float* input, const float* filter, int size) {
    __shared__ float shared_input[32];
    int tid = threadIdx.x;
    shared_input[tid] = 0.0f;
    
    for (int i = tid; i < size; i += blockDim.x) {
        shared_input[tid] += input[i] * filter[i];
    }
    // Remove __syncthreads() here
    // __syncthreads();
    
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_input[i];
        }
        return sum;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* filters, float* output, int size, int num_filters) {
    int filter_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (filter_idx >= num_filters) return;
    
    float result = apply_filter(input, filters + filter_idx * size, size);
    output[blockIdx.x] = result * 0.5f; // Apply half power
}
