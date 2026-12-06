// task: Update particle positions (float) and apply dynamic range clamping.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos(float): input/output particles positions
// bounds: pos is not null, gridDim.x * blockDim.x >= number of particles
// launch: 1D block with at least one thread

__device__ float clamp(float value, float minVal, float maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

extern "C" __global__ void kernel_entry(float* pos, int numParticles, float minRange, float maxRange) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numParticles) return;

    // Remove the atomic operation to introduce a WAW race
    pos[index] = clamp(pos[index], minRange, maxRange); // Non-atomic write instead of atomicAdd/Exch/CAS
}
