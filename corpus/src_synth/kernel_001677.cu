// task: Element-wise ceil for half precision
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // Remove bounds guard
        output[idx] = ceil(input[idx]);  // Shift read index by +1
    }
}
