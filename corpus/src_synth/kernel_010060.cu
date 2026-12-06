// task: Calculate European call payoff (float) for an array of paths, writing to a separate array.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   paths - float pointer to input paths, strike - float, out - float pointer to output payoffs
// bounds: paths and out are at least n elements long
// launch: (n + 255) / 256 threads per block, blocks as needed

__device__ float maxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* paths, float strike, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change to out-of-bounds write
        return;
    }

    float path_value = paths[idx];
    float payoff = maxf(path_value - strike, 0.0f);
    out[idx] = payoff;  // Out-of-bounds write here

    __syncthreads();
}
