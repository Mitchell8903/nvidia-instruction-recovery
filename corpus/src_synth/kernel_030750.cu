// task: Karplus-Strong string algorithm update (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input - input signal array, float* output - output signal array, int len - length of the arrays
// bounds: len > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* input, float* output, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < len - 1) {
        float temp = input[idx];
        output[idx] = temp;
        output[idx] += 0.5f * input[idx + 1]; // Removed __syncthreads()
    }
}
