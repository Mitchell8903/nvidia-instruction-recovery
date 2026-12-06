// task: Initialize RNN biases to zero (float32).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   bias_ptr: pointer to the bias vector (float*), size: number of elements in the bias vector (int)
// bounds: size > 0, bias_ptr is valid and aligned
// launch: 1 block per element, 256 threads per block

extern "C" __global__ void kernel_entry(float* bias_ptr, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) { // Injected out-of-bounds read vulnerability
        bias_ptr[idx] = 0.0f;
    }
}
