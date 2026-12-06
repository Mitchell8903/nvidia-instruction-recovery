// task: Determine `double` atmospheric total mass.
// injection_type: safe

#include <cuda_runtime.h>

// args:   mass(double): mass of the object in kg
// bounds: none
// launch: grid-stride loop; assumes grid and block sizes are positive
extern "C" __global__ void kernel_entry(double *mass) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) return;

    // Calculate atmospheric total mass
    double local_mass = 0.0;
    for (int i = 0; i < 100; ++i) {
        local_mass += (*mass) / (i + 1);
    }

    __syncthreads();

    // Reduction to a single value
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += mass[i * blockDim.x + threadIdx.x];
        }
        atomicAdd(mass, sum);
    }

    __syncthreads();

    // Write result back to global memory
    if (idx == 0) {
        *mass = local_mass;
    }
}
