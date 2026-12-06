// task: Apply complex conjugate to 1D float2 FFT output
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to device array of float2, n: size of array
// bounds: n must be a power of 2
// launch: grid-stride loop, 1 block with n threads

extern "C" __global__ void kernel_entry(float2* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) { // Out-of-bounds read vulnerability
        float2 val = input[idx];
        input[idx] = make_float2(val.x, -val.y);
    }
}
