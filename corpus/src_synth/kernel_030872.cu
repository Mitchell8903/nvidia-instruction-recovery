// task: Delay line with feedback for echo simulation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* feedback, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) {
        return;
    }
    
    // Removed __syncthreads()
    output[idx] = input[idx] + feedback[idx];
}
