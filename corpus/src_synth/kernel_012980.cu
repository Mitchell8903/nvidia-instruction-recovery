// task: Calculate sum of squares of float vector
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    float square = input[idx] * input[idx];
    output[0] = square; // Race condition introduced: multiple threads write to the same address
}
