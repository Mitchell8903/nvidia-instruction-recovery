// task: Compute center of mass for a set of particles (float, global reduction using `atomicAdd`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void atomicAdd3(float* target, const float* src) {
    int idx = threadIdx.x;
    target[idx] += src[idx];
}

extern "C" __global__ void kernel_entry(float *positions, float *com, int nParticles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nParticles) return;

    float px = positions[i*3];
    float py = positions[i*3+1];
    float pz = positions[i*3+2];

    atomicAdd(&com[0], px);
    atomicAdd(&com[1], py);
    atomicAdd(&com[2], pz);

    if (threadIdx.x < 16) { // divergent branch
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        com[0] /= nParticles;
        com[1] /= nParticles;
        com[2] /= nParticles;
    }
}
