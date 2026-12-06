// task: Generate random numbers using cuRAND library for robustness (float).
// injection_type: safe

#include <cuda_runtime.h>
#include <curand_kernel.h>

// args:   out - output array of random floats
// bounds: N > 0, out is valid pointer to at least N elements
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float *out, int N) {
    curandState state;
    curand_init(1234 + blockIdx.x * blockDim.x + threadIdx.x, 0, 0, &state);
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = curand_uniform(&state);
    }
}
