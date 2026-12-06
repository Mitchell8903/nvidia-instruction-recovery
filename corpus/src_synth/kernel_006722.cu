// task: Calculate the maximum particle density in the system (float, reduction).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   particles: array of float representing particle positions and densities
// bounds: N is the number of particles, N > 0
// launch: N threads per block

__device__ float max_value(float a, float b) {
    return (a > b) ? a : b;
}

extern "C" __global__ void kernel_entry(const float* particles, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    if (idx >= N) return;

    float local_max = 0.0f;
    for (long long i = idx; i <= N; i += N) { // Change here: remove bounds check
        local_max = max_value(local_max, particles[i]); // Change here: shift read index by +1
    }

    __shared__ float shared_max[256];
    int tid = threadIdx.x;
    shared_max[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_max[tid] = max_value(shared_max[tid], shared_max[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = shared_max[0];
    }
}
