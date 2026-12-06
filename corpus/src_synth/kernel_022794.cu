// task: Initialize pBest fitness (double) for all particles using a single kernel launch and grid-stride loop.
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: array of particle states, n: number of particles, size of each particle state, init_val: initial fitness value
// bounds: n > 0, p is allocated and accessible, init_val is valid for double type
// launch: grid-stride loop over particles

extern "C" __global__ void kernel_entry(double* p, int n, double init_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    while (idx < static_cast<long long>(n)) {
        p[idx] = init_val;
        idx += gridDim.x * blockDim.x;
    }
}
