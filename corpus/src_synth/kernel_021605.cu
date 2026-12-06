// task: Evaluate float objective function f(x) per individual.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float f(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(float* x, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i <= static_cast<long long>(n)) {  // Change from < to <=
        float result = f(x[i]);
        // Store or use the result as needed
    }
}
