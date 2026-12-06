// task: Initialize gBest fitness (float) to positive infinity.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* gBest, long long numParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < numParticles) {
        float temp = __int_as_float(0x7f800000); // Positive infinity
        gBest[idx] = temp; // Swap the order of read and write
    }
}
