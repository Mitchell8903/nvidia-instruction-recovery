// task: FEM calculate reaction vector from source term (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src: pointer to the source term array (float)
// bounds: src is accessible at indices [0, N-1]
// launch: grid stride loop with block size 256 and minimum of 1 block

__device__ float calculate_reaction(float src) {
    // Example reaction function: identity
    return src;
}

extern "C" __global__ void kernel_entry(const float* src, float* out, long long N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        out[idx] = calculate_reaction(src[idx]);
    }
}
