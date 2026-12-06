// task: Exponentially weighted moving average (EWMA) filter (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data array, length: number of elements in the array
// bounds: input is not empty
// launch: grid-stride loop over the input array

__device__ float ewma(float value, float alpha) {
    return alpha * value + (1.0f - alpha);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int length, float alpha) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= length) {
        return;
    }
    
    float result = input[index];
    for (long long i = 1; i <= index; ++i) {
        result = ewma(input[index - i], alpha);
    }
    
    output[index] = result; // Race condition: write before read
}
