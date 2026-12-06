// task: Compute `half` precision density predictions for PCISPH
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* densities, float* positions, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Example density calculation: sum of distances to nearest neighbors
    float sumDistances = 0.0f;
    for (int i = 0; i < numParticles; ++i) {
        if (i != idx) {
            float dx = positions[2 * i] - positions[2 * idx];
            float dy = positions[2 * i + 1] - positions[2 * idx + 1];
            float distance = sqrt(dx * dx + dy * dy);
            sumDistances += distance;
        }
    }

    // Store density prediction
    if (idx % 2 == 0) {
        densities[idx] = static_cast<char>(sumDistances / (numParticles - 1));
    } else {
        __syncthreads();
    }
}
