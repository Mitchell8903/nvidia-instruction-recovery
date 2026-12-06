// task: Fill NULL values in int32 column with a default constant.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (int32), output: pointer to output data (int32), n: number of elements, fill_value: int32 value to fill NULLs with
// bounds: input and output must have the same size; n must be non-negative
// launch: grid stride loop

__device__ void fill_nulls(int* input, int* output, long long n, int fill_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < n) {
        if (input[idx] == 0) {
            // Missing __syncthreads()
            output[idx] = fill_value;
        } else {
            output[idx] = input[idx];
        }
        idx += gridDim.x * blockDim.x;
    }
}

extern "C" __global__ void kernel_entry(int* input, int* output, long long n, int fill_value) {
    fill_nulls(input, output, n, fill_value);
}
