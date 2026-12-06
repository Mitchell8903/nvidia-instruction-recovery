// task: Compute pressure force and mark particles experiencing high pressure (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *pressures: input pressures, float *flags: output flags, float threshold: pressure threshold
// bounds: pressures and flags must be accessible by all threads, array size is known at launch
// launch: grid-stride loop, each thread processes one particle

__device__ void markHighPressure(float pressure, float threshold, int *flag) {
    if (pressure > threshold) {
        *flag = 1; // Removed atomicAdd, replaced with plain non-atomic write
    } else {
        *flag = 0; // Removed atomicExch, replaced with plain non-atomic write
    }
}

extern "C" __global__ void kernel_entry(float *pressures, float threshold, int *flags, int nParticles) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < nParticles) {
        markHighPressure(pressures[tid], threshold, flags + tid); // Removed if (threadIdx.x == 0)
    }
}
