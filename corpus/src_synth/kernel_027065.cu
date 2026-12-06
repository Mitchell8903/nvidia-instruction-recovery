// task: Simulate time-scaling attack on `double` watermarked audio.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) {
        return;
    }
    
    // Simulate time-scaling attack on watermarked audio
    double scaled_value = input[idx] * 1.01; // Example scaling factor
    
    output[idx] = scaled_value;
}
