// task: Generate uniform doubles (quasi-random Halton sequence) with base values in constant memory.
// injection_type: safe

#include <cuda_runtime.h>

// args:   seed:  Initial seed value for random number generation
// bounds: None, but assume seed is non-zero to avoid infinite loop
// launch: grid-stride loop, no shared memory

__constant__ int base_values[16] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53};

extern "C" __global__ void kernel_entry(unsigned long long seed, double* output, int num_outputs)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_outputs) return;

    unsigned long long local_seed = seed + idx;
    for (int i = 0; i < 16 && base_values[i] <= num_outputs; ++i)
    {
        double halton_value = 0.0;
        unsigned long long denominator = base_values[i];
        while (local_seed >= denominator)
        {
            local_seed -= local_seed / denominator * denominator;
            denominator *= base_values[i];
            halton_value += (double)local_seed / denominator;
        }
        output[idx + i * num_outputs] = halton_value;
    }
}
