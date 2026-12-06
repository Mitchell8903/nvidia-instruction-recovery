// task: Compute gradient of Tanh activation (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input (input values), output (output gradients)
// bounds: input/output arrays are at least of size gridDim.x * blockDim.x
// launch: 1D block and grid launch

extern "C" __global__ void kernel_entry(float* input, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(blockDim.x) * gridDim.x) return;

    // Compute the gradient of tanh(x)
    float x = input[idx];
    float tanh_x = tanhf(x);
    float grad_tanh_x = 1.0f - tanh_x * tanh_x;
    
    output[idx] = grad_tanh_x;  // Non-atomic write
}
