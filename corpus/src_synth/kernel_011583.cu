// task: Reduction for exponentiated sum (log-sum-exp trick) for float array
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - pointer to float array, n - number of elements in the array
// bounds: input is a valid pointer to at least n floats, n > 0
// launch: grid-stride loop with each thread processing one element

__device__ float exp_sub(float x) {
    return __expf(x);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    float max_val = -2.3e38f; // Minimum value for a float
    for (int i = 0; i < n; ++i) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += exp_sub(input[i] - max_val);
    }

    *output = __logf(sum) + max_val;
}
