// task: Compute hadron masses from effective propagators (double)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* __restrict__ masses, const double* __restrict__ propagators, int num_propagators) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_propagators) {
        return;
    }
    
    double mass = 0.0;
    for (int i = 0; i < num_propagators; ++i) {
        mass += propagators[idx * num_propagators + i] * propagators[i * num_propagators + idx];
    }
    masses[idx] = mass;
}
