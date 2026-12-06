// task: Accumulate particle velocities for NPT Parrinello-Rahman barostat (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   particles: input, float[N] array of velocities; out: output, float[N] array to accumulate velocities; N: number of particles
// bounds: 0 <= i < N
// launch: grid size: (N + blockDim.x - 1) / blockDim.x, block size: any

extern "C" __global__ void kernel_entry(float* particles, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();
    }

    atomicAdd(&out[idx], particles[idx]);
}
