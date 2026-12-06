// task: Generate uniform unsigned long long numbers (PCG64) per thread to global memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    unsigned long long *output,
    unsigned long long init_state,
    unsigned long long increment,
    unsigned long long stream_index)
{
    const unsigned int tid = threadIdx.x;
    const unsigned int bid = blockIdx.x;
    const unsigned int bdim = blockDim.x;

    const unsigned int total_threads = bdim * gridDim.x;

    for (unsigned int i = tid + bid * bdim; i < total_threads; i += bdim * gridDim.x)
    {
        // PCG64 random number generation
        unsigned long long old_state = init_state;
        output[i] = old_state;  // Write before read
        init_state = old_state * increment + stream_index;

        __syncthreads();
    }
}
