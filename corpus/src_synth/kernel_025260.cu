// task: General: Compute `log_softmax` for a float array
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input float array, output: Output float array, n: Size of the array
// bounds: 0 <= i < n
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float max_val = -__FLT_MAX__;
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        max_val = fmaxf(max_val, input[i]);
    }
    __syncthreads();

    float sum_exp = 0.0f;
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
        float exp_val = expf(input[i] - max_val);
        sum_exp += exp_val;
    }
    __syncthreads();

    output[idx + 1] = logf(sum_exp) + input[idx] - max_val; // OOB WRITE
}
