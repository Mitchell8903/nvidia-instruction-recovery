// task: Evaluate N-D integral of a complex function using PCG64 RNG, global array RNG state, and cooperative group double reduction, with dynamic N.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   func - pointer to the integrand function
//         state - shared state for PCG64 RNG
//         x - global array of integration points
//         weights - global array of weights
//         N - number of points and weights
// bounds: 0 <= i < N, N is dynamic
// launch: grid-stride loop with dynamic block size

extern "C" __global__ void kernel_entry(
    float (*func)(const float*, const char*),
    unsigned long long* state,
    const float* x,
    const float* weights,
    int N
) {
    // Shared memory for double reduction
    __shared__ float shared_sum[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    // Compute local sum
    float local_sum = func(&x[i], reinterpret_cast<const char*>(&state[tid]));

    // Double reduction using PCG64 RNG for random access
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            local_sum += __shfl_xor_sync(0xFFFFFFFF, local_sum, s);
        }
        __syncthreads();
    }

    // Write result to shared memory
    if (tid < blockDim.x / 2) {
        shared_sum[tid] = local_sum;
    }
    __syncthreads();

    // Reduction on shared memory
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x / 2) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Write final result to global memory
    if (tid == 0) {
        atomicAdd(&state[blockIdx.x], shared_sum[0]);
    }
}
