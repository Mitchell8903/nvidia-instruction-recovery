// task: Perform generational replacement, copying new population over old.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* new_pop, char* old_pop, int pop_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < pop_size) {
        new_pop[tid] = old_pop[tid];
    }
}
