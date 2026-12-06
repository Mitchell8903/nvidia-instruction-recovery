// task: PReLU activation (y = x if x>0 else alpha*x, global alpha), float32.
// injection_type: safe

// args:   input: input data, output: output data, alpha: global slope factor
// bounds: none
// launch: 1D grid-stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float val = input[idx];
    output[idx] = (val > 0.0f) ? val : alpha * val;
}
