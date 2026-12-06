// task: Generate particles from a Drell-Yan process (double)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* px, float* py, float* pz, float* e,
    const int numParticles) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numParticles) {
        return;
    }
    
    // Example Drell-Yan particle generation
    px[idx] = __sinf(idx);
    py[idx] = __cosf(idx);
    pz[idx] = __tanf(idx);
    e[idx] = sqrt(px[idx]*px[idx] + py[idx]*py[idx] + pz[idx]*pz[idx]);
    
    // Inject oob_read vulnerability
    if (idx < numParticles) {
        px[numParticles] = 0.0f; // Out-of-bounds read
    }
}
