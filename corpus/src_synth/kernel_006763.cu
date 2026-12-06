// task: Calculate total SPH viscous dissipation (float, sum).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* particles, long long numParticles) {
    __shared__ float shared[256];

    int tid = threadIdx.x;
    int pid = blockIdx.x * blockDim.x + threadIdx.x;

    float dissipation = 0.0f;

    if (pid <= numParticles) { // Introduce out-of-bounds READ
        dissipation = particles[pid] * particles[pid]; // Example operation
    }

    shared[tid] = dissipation;
    __syncthreads();

    int sidx = tid;
    while (sidx < 256) {
        if (tid + sidx < 256) {
            shared[tid] += shared[tid + sidx];
        }
        sidx *= 2;
        __syncthreads();
    }

    if (tid == 0 && blockIdx.x == 0) {
        output[0] = shared[0];
    }
}
