// task: Float 1D Vector Phase (complex to real)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to float32 complex vector; output: pointer to float32 real vector; size: size of the vectors
// bounds: input and output must be at least 'size' elements long; size > 0
// launch: grid-stride loop; block size = (1, 1, 1); grid extent depends on 'size'
extern "C" __global__ void kernel_entry(float2* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx].x;
    }
}
