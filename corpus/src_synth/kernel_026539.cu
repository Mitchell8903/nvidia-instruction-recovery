// task: Calculate 16D integral with Importance Sampling (exponential PDF per dimension, using log-sum-exp trick), PCG32 RNG, per-thread state, and warp-level double reduction.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input:    float[16] - Input 16D vector for importance sampling.
// bounds: input must be non-zero; output will always be positive.
// launch: gridDim.x * blockDim.x must be at least the number of dimensions (16).
extern "C" __global__ void kernel_entry(float* output, const float* input) {
    extern __shared__ float shared[];

    unsigned int tid = threadIdx.x;
    unsigned int wid = tid / warpSize;

    float sum = 0.0f;

    // Each thread samples a dimension and updates the sum
    for (unsigned int d = wid; d < 16; d += gridDim.x * blockDim.x) {
        float x = __expf(-input[d]);
        sum += x;
    }

    // Warp-level double reduction
    for (int s = warpSize / 2; s > 0; s /= 2) {
        if (tid < s)
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, s);
    }

    if (tid == 0) {
        output[blockIdx.x] = __expf(-sum); // Removed __syncthreads()
    }
}
