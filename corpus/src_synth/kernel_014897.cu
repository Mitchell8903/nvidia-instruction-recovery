// task: Distribute initial particle positions uniformly in a volume (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *positions, float volumeSize, int numParticles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Calculate the position in each dimension
    float step = volumeSize / sqrtf(numParticles);
    positions[idx] = step * (idx + 1); // Out-of-bounds write: shift by +1
}
