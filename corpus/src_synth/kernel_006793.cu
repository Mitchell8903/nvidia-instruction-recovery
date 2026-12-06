// task: MD neighbor list construction with a padding region (float, larger cutoff).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions: float* - particle positions
// bounds: positions array is accessible within grid bounds
// launch: gridDim.x * blockDim.x >= numParticles

extern "C" __global__ void kernel_entry(float* positions, char* paddingRegion, int numParticles, float cutoff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float x = positions[idx * 3];
    float y = positions[idx * 3 + 1];
    float z = positions[idx * 3 + 2];

    for (int j = 0; j <= numParticles; ++j) { // Change to j <= numParticles
        if (idx == j) continue;

        float dx = x - positions[j * 3];
        float dy = y - positions[j * 3 + 1];
        float dz = z - positions[j * 3 + 2];

        float distSquared = dx * dx + dy * dy + dz * dz;
        if (distSquared <= cutoff * cutoff) {
            // Check bounds for padding region
            int paddingIndex = idx * numParticles + j; // No change here
            if (paddingIndex < numParticles * numParticles) {
                paddingRegion[paddingIndex] = 1;
            }
        }
    }
}
