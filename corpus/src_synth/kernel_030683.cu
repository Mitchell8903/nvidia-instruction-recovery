// task: FEM 3D element-wise calculation of sound intensity (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nodes - array of node coordinates (3 floats per node)
// bounds: nodes has at least 8 elements for a valid tetrahedron
// launch: grid size must be 1, block size must be 1

__device__ float calculateSoundIntensity(float* nodes) {
    // Example calculation: sum of absolute values of node coordinates
    float intensity = 0.0f;
    for (int i = 0; i < 8 * 3; ++i) {
        intensity += fabs(nodes[i]);
    }
    return intensity;
}

extern "C" __global__ void kernel_entry(float* nodes, float* intensities, int numElements) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < numElements; ++i) {
            // Removed __syncthreads()
            float intensity = calculateSoundIntensity(&nodes[i * 8 * 3]);
            intensities[i] = intensity; // Race condition here
        }
    }
}
