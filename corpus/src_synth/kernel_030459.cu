// task: PIC particle sink removal (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void clamp(float& value, float minVal, float maxVal) {
    if (value < minVal) value = minVal;
    else if (value > maxVal) value = maxVal;
}

extern "C" __global__ void kernel_entry(float* particles, int numParticles, float sinkThreshold) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < numParticles) {
        clamp(particles[index], -1.0f, 1.0f);
        if (particles[index] < sinkThreshold) {
            particles[index] = 0.0f;
        }
    }
}
