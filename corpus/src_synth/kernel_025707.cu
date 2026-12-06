// task: Generate uniform doubles (0,1) using PCG generator per thread.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int seed, int *output)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // PCG parameters
    unsigned long long state = (unsigned long long)seed + tid;
    
    // PCG algorithm
    const unsigned long long multiplier = 6364136223746393253ULL;
    const unsigned long long increment = 1442695040888963407ULL;
    
    state = state * multiplier + increment;
    const unsigned int output_value = (unsigned int)(state >> 32);
    
    // Convert to double in [0, 1)
    output[tid] = (double)output_value / 4294967296.0;  // Removed __syncthreads()
}
