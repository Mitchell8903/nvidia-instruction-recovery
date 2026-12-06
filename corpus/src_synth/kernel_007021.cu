// task: Compute average force magnitude for convergence testing (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* forces, const int* counts, float* averages, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float sum = 0.0f;
    for (int i = 0; i < counts[idx]; ++i) {
        int forceIdx = idx * counts[idx] + i;
        float fx = forces[forceIdx * 3 + 0];
        float fy = forces[forceIdx * 3 + 1];
        float fz = forces[forceIdx * 3 + 2];
        sum += sqrtf(fx * fx + fy * fy + fz * fz);
    }

    __shared__ float sharedSum[256];
    int tid = threadIdx.x;
    sharedSum[tid] = (tid < numParticles) ? sum : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sharedSum[tid] += sharedSum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        averages[blockIdx.x] = sharedSum[0] / counts[idx];
    }
}
