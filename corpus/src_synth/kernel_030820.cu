// task: Waveguide synthesis update with nonlinear elements (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, float* parameters, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= length) return;

    // Nonlinear element update without atomicity
    output[idx] = input[idx] * input[idx] + parameters[0];
}
