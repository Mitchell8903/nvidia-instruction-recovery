// task: Update particle positions from a `double` precision velocity array (double3)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *positions, double3 *velocities, int numParticles)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= static_cast<long long>(numParticles)) {
        return;
    }
    
    positions[idx * 3 + 2] += velocities[idx].z; // Removed __syncthreads() here
    positions[idx * 3 + 0] += velocities[idx].x;
    positions[idx * 3 + 1] += velocities[idx].y;
}
