// task: Evaluate the solvation free energy contribution from Born radii (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   charge1: charge of first atom (float)
//         charge2: charge of second atom (float)
//         distance: distance between atoms (float)
// bounds: 0 <= gridDim.x, blockDim.x <= INT_MAX
// launch: at least one thread per pair of atoms

__device__ float born_radius(float charge) {
    // Simplified Born radius formula for demonstration
    return 1.0f / sqrt(fabs(charge));
}

extern "C" __global__ void kernel_entry(const float* charges, const float* distances, float* results) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < gridDim.x * blockDim.x) {
        float charge1 = charges[2 * index];
        float charge2 = charges[2 * index + 1];
        float distance = distances[index];
        
        float radius1 = born_radius(charge1);
        float radius2 = born_radius(charge2);
        
        // Avoid division by zero
        if (distance > 0.0f) {
            float free_energy = -4.0f * M_PI * charge1 * charge2 * (radius1 + radius2) / distance;
            results[index + 1] = free_energy; // Out-of-bounds write
        } else {
            results[index] = 0.0f; // Handle zero distance case
        }
    }
}
