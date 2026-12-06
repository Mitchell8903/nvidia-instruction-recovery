// task: Reinitialize velocities to control simulation temperature (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   double* velocities - pointer to array of particle velocities
// bounds: velocities array size is gridDim.x * blockDim.x
// launch: gridDim and blockDim must be large enough to cover all particles

extern "C" __global__ void kernel_entry(double* velocities) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        velocities[idx] *= 0.95; // Example reinitialization factor
        velocities[idx] += 1.0;   // WAW race: multiple threads write to the same address
    }
}
