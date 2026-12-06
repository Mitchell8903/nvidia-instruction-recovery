// task: Compute `half` precision external forces for boundary layers
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* forces, char* positions, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    // Example operation: compute force based on position
    float x = static_cast<float>(positions[idx] & 0xFF);
    float y = static_cast<float>((positions[idx] >> 8) & 0xFF);
    float z = static_cast<float>((positions[idx] >> 16) & 0xFF);

    // Compute force (simplified example)
    float f = x * x + y * y + z * z;

    // Store result in forces array
    if (idx <= numParticles) { // oob_write vulnerability
        forces[idx] = static_cast<char>(f);
    }
}
