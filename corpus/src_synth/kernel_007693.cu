// task: Calculate fluid-solid interaction forces using dummy particles (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos[3*N]: positions of N particles, float[3]
// bounds: N > 0, pos is properly aligned for float arrays
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* pos, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    // Dummy calculation: sum of distances to all other particles
    float force = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (i != idx) {
            float dx = pos[3 * idx + 0] - pos[3 * i + 0];
            float dy = pos[3 * idx + 1] - pos[3 * i + 1];
            float dz = pos[3 * idx + 2] - pos[3 * i + 2];
            float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            force += dist;
        }
    }
    
    // Introduce barrier divergence
    if (threadIdx.x < N / 2) {
        __syncthreads();
    }
    
    // Store the force back to position array for simplicity
    pos[3 * idx + 0] = force;
}
