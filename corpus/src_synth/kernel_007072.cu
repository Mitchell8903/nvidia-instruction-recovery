// task: Update atomic velocities from a pre-calculated force array (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vel: double* - output velocity array, size = gridDim.x * blockDim.x
//         pos: const double* - input position array, size = gridDim.x * blockDim.x
//         force: const double* - input force array, size = gridDim.x * blockDim.x
// bounds: vel and force arrays are guaranteed to be of the same size
// launch: 1D launch with blockDim.x threads

extern "C" __global__ void kernel_entry(double* vel, const double* pos, const double* force) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // WAW data race injection: replace atomicAdd with a plain write
    vel[idx] = vel[idx] + force[idx];  // Removed atomicAdd, introduced WAW race
}
