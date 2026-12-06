// task: Apply boundary conditions to velocities (e.g., no-slip, free-slip, float3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   velocities: pointer to velocity float3 array, size: number of elements in velocities array
// bounds: velocities is a valid pointer, size > 0
// launch: grid stride loop with explicit bounds checks

extern "C" __global__ void kernel_entry(float3* velocities, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        // Apply boundary conditions (example: no-slip at boundaries)
        if (idx == 0 || idx == size - 1) {
            velocities[idx] = make_float3(0.0f, 0.0f, 0.0f);
        } else {
            // Free-slip condition
            velocities[idx].x += 2.0f * (velocities[idx + 1].x - velocities[idx].x); // OOB read here
            velocities[idx].y += 2.0f * (velocities[idx + 1].y - velocities[idx].y);
            velocities[idx].z += 2.0f * (velocities[idx + 1].z - velocities[idx].z);
        }
    }
}
