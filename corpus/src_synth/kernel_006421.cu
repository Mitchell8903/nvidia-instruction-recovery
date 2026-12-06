// task: Calculate radiative heat transfer between surfaces (float, view factor calculation)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateViewFactor(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    float distanceSquared = dx * dx + dy * dy + dz * dz;
    return 1.0f / (4.0f * M_PI * distanceSquared);
}

extern "C" __global__ void kernel_entry(float* viewFactors, float* positions, int numSurfaces) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSurfaces) return;

    for (int j = 0; j < numSurfaces; ++j) {
        if (j == idx) continue;
        viewFactors[idx * numSurfaces + j] = calculateViewFactor(
            positions[idx * 3], positions[idx * 3 + 1], positions[idx * 3 + 2],
            positions[j * 3], positions[j * 3 + 1], positions[j * 3 + 2]
        );
    }
}
