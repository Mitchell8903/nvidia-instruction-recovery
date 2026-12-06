// task: Apply clamping boundary conditions (half) to particle velocities.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(char* velocities, int numParticles, float minVel, float maxVel) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) return;

    float* velPtr = reinterpret_cast<float*>(velocities);
    velPtr[idx] = clamp(velPtr[idx], minVel, maxVel);
}
