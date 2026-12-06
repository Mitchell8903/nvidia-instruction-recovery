// task: Compute logarithm for double precision
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    output[idx] = log(input[idx]);
}
