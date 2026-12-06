// task: Add random perturbation to initial velocity field (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   velocity: float3* - pointer to the input velocity field
// bounds: gridDim.x * blockDim.x elements in velocity array
// launch: 1D launch with gridDim.x = (number of elements + blockDim.x - 1) / blockDim.x, blockDim.x as desired

extern "C" __global__ void kernel_entry(float3* velocity) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float perturbation = __sinf(idx * 12.345f); // Simple pseudorandom perturbation
        velocity[idx].x += perturbation; // Race here due to missing barrier
        velocity[idx].y += perturbation;
        velocity[idx].z += perturbation;
    }
}
