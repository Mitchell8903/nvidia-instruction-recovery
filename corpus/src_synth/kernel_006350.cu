// task: Update particle attributes (e.g., color, opacity) based on physical properties (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   positions: float3* (input) - particle positions
// bounds: positions array is valid for all indices within the grid
// launch: expects grid size to match number of particles
extern "C" __global__ void kernel_entry(float3* positions, char* colors, int numParticles)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Example operation: update color based on position z-component
    float z = positions[idx].z;
    colors[idx] = static_cast<char>(255 * fminf(fmaxf(z, 0.0f), 1.0f));
}
