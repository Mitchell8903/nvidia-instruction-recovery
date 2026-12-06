// task: Element-wise square (x*x) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(n)) {
        // Injected WAW data race vulnerability
        output[0] = input[idx] * input[idx];  // Removed the conditional and replaced with a non-atomic write to the same address
    }
}
