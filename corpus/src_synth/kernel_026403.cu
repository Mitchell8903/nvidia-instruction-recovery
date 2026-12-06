// task: Evaluate 3D integral with Importance Sampling (Exponential PDF for each dimension), LCG RNG, per-thread state, and shared memory double reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   integral_range - float[3] array containing the integration range for each dimension
// bounds: integral_range is assumed to be non-negative and grid/block sizes are positive
// launch: 1D block, 1D grid

extern "C" __global__ void kernel_entry(float* integral_range) {
    extern __shared__ float shared_data[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize thread state with LCG RNG
    unsigned long long seed = (gid * 123456789ULL) % 0xFFFFFFFFFFFFFFF;
    unsigned long long multiplier = 1103515245ULL;
    unsigned long long increment = 12345;

    float result = 0.0f;

    // Grid-stride loop for integration
    for (long long i = gid; i < integral_range[0]; i += gridDim.x * blockDim.x) {
        // Sample using exponential PDF and LCG RNG
        float u1 = ((float)(seed & 0xFFFFFFFF)) / 0xFFFFFFFFU;
        seed = (seed * multiplier + increment) % 0xFFFFFFFFFFFFFFF;
        float x = -log(u1) * integral_range[3];

        float u2 = ((float)(seed & 0xFFFFFFFF)) / 0xFFFFFFFFU;
        seed = (seed * multiplier + increment) % 0xFFFFFFFFFFFFFFF;
        float y = -log(u2) * integral_range[4];

        float u3 = ((float)(seed & 0xFFFFFFFF)) / 0xFFFFFFFFU;
        seed = (seed * multiplier + increment) % 0xFFFFFFFFFFFFFFF;
        float z = -log(u3) * integral_range[5];

        // Perform integration
        result += exp(-(x*x + y*y + z*z));
    }

    // Shared memory reduction
    shared_data[tid] = result;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    // Write the final result to global memory
    if (tid == 0) {
        integral_range[7] = shared_data[0];  // Out-of-bounds write: accessing element at index 7
    }
}
