// task: Perform generational replacement for float population (all parents replaced by offspring).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *parents - input parent population
//         float *offspring - output offspring population
//         int    pop_size  - size of the population (number of elements)
// bounds: pop_size > 0, parents and offspring are valid pointers to at least pop_size floats
// launch: grid-stride loop, each thread processes one parent/offspring pair

__device__ float distance(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(float *parents, float *offspring, int pop_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < pop_size) {
        // Simple generational replacement: offspring replace parents
        offspring[idx] = parents[idx];
    }
}
