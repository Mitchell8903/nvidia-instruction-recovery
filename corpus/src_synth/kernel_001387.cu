// task: Compute element-wise derivative of ReLU (float32).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Input float array
// bounds: 0 <= idx < N
// launch: grid-stride loop over N elements
extern "C" __global__ void kernel_entry(float* input, const int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float value = input[idx];
    float derivative = (value > 0.0f) ? 1.0f : 0.0f;
    input[idx + 1] = derivative; // Out-of-bounds write

    __syncthreads();
}
