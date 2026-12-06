// task: Element-wise tensor square root (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input data in global memory
// bounds: grid size and block size are arbitrary, but must be non-zero
// launch: any valid CUDA launch configuration
extern "C" __global__ void kernel_entry(float* output, const float* input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= static_cast<long long>(size)) { // Change this line to introduce out-of-bounds read
        output[idx] = sqrtf(input[idx]);
    }
}
