// task: Generate antithetic normal variates for MC simulation (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *output, float *input1, float *input2, int n
// bounds: n > 0, input1 and input2 are valid for n elements
// launch: grid-stride loop with single block

extern "C" __global__ void kernel_entry(float *output, float *input1, float *input2, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) {  // Change from < to <=
        output[idx] = -input1[idx];
    }
}
