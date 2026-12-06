// task: Deduplicate a sorted float array, storing unique values rounded to N decimal places.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the sorted input array
//         output: pointer to the output array
//         size: number of elements in the input array
// bounds: input is sorted, 0 <= N <= 7 where N is the number of decimal places to round to
// launch: grid-stride loop with block size >= 256

__device__ float round_to_n_decimal_places(float value, int n) {
    const float scale = powf(10.0f, n);
    return floorf(value * scale + 0.5f) / scale;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int size, int n) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= size) {
        return;
    }
    
    float current_value = input[global_idx];
    float previous_value = -INFINITY;
    
    for (long long i = 1; i < size; ++i) {
        if (input[i] != previous_value) {
            __syncthreads(); // Missing sync barrier here
            output[i - 1] = round_to_n_decimal_places(current_value, n);
            current_value = input[i];
        }
        previous_value = input[i];
    }
    
    output[size - 1] = round_to_n_decimal_places(current_value, n);
}
