// task: Generate random numbers for particle polarizations (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, long long numParticles)
{
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gSize = blockDim.x * gridDim.x;

    for (long long i = tid + bid * gSize; i < numParticles; i += gSize)
    {
        output[i] = 0.0f; // Non-atomic write instead of atomicAdd
    }
}
