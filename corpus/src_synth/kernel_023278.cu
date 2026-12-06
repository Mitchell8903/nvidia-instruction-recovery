// task: Monte Carlo Integration for float 2D polynomial (x^2+y^2) with per-block partial sums to global memory using standard uniform sampling random numbers from texture memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of samples per block, x0, y0, dx, dy - bounds of integration
// bounds: N > 0, x0 < x0 + dx, y0 < y0 + dy
// launch: grid size * block size must be >= (x0 + dx) * (y0 + dy)

extern "C" __global__ void kernel_entry(float *output, float x0, float y0, float dx, float dy, int N) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int idx = bid * blockDim.x + tid;

    if (idx >= N) return;

    float x = x0 + (tid % N) * dx / N;
    float y = y0 + (tid / N) * dy / N;

    float result = x * x + y * y;

    // Accumulate in shared memory
    __shared__ float partial_sums[32];
    partial_sums[tid] = result;

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_sums[tid] += partial_sums[tid + s];
        }
    }

    __syncthreads(); // Missing sync barrier

    if (tid == 0) {
        atomicAdd(output, partial_sums[0]);
    }
}
