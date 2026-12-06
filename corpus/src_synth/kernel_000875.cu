// task: ELU activation (y = x if x>0 else alpha*(exp(x)-1)), float32.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float elu(float x, float alpha) {
    return x > 0 ? x : alpha * (expf(x) - 1);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Injection: change "<" to "<="

        output[idx] = elu(input[idx], alpha);
    }
}
