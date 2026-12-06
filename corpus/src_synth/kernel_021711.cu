// task: Apply single-bit mutation for int population with `__popc` optimization.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pop: input integer population
// bounds: none
// launch: min blockDim.x = 1
extern "C" __global__ void kernel_entry(int* pop) {
    int tid = threadIdx.x;
    if (tid >= gridDim.x * blockDim.x) return;

    long long idx = static_cast<long long>(tid);
    __popc(static_cast<unsigned>(idx)); // Removed syncthreads()
    pop[idx] ^= 1 << __popc(static_cast<unsigned>(idx));
}
