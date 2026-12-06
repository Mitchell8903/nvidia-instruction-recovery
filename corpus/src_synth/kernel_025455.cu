// task: Apply Scaled Exponential Linear Unit (SELU) activation (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

static __device__ float selu(float x, float scale = 1.0507f, float alpha = 1.67326f) {
    return x >= 0 ? scale * x : scale * alpha * (exp(x) - 1);
}

extern "C" __global__ void kernel_entry(float* input, long long num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) { // Change to oob_read
        input[idx] = selu(input[idx]);
    }
}
