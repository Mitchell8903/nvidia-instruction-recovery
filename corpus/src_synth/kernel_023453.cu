// task: Simpson's 1/3 Rule for fixed-point (int8) UDF values from global memory, accumulating in float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the array of int8_t values, n: number of elements, output: pointer to store the result as a float
// bounds: n >= 1
// launch: (n + 2) / 3 blocks, 1 thread per block

__device__ float simpsons_rule(int8_t* input, long long n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return 0.0f;

    float result = 0.0f;
    long long j = i * 3; // Simpson's rule requires every third element
    if (j < n - 1) {
        result += input[j] / 6.0f;
        __syncthreads(); // Removed here
        if (j + 1 < n) result += input[j + 1] * 2.0f / 3.0f;
        if (j + 2 < n) result += input[j + 2] / 6.0f;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int8_t* input, int n, float* output) {
    *output = simpsons_rule(input, static_cast<long long>(n));
}
