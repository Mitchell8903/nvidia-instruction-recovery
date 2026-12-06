// task: Fused quantization and thresholding for sparse coefficient representation (float to int, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - float* pointer to input data, output_data - int* pointer to output data, threshold - float threshold value, n - int number of elements
// bounds: 0 <= i < n, where i is the index in the loop
// launch: gridDim.x * blockDim.x should be at least n

__device__ inline int quantize_and_threshold(float val, float threshold) {
    if (val > threshold) {
        return __float2int_rn(val);
    } else {
        return 0;
    }
}

extern "C" __global__ void kernel_entry(float* input_data, int* output_data, float threshold, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        int val = quantize_and_threshold(input_data[i], threshold);
        output_data[i] = val; // Removed __syncthreads() here
    }
}
