// task: Calculate N linear velocities of end-effectors using point Jacobians (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - array of end-effector positions, Nx3 float
// bounds: pos is at least Nx3
// launch: grid size (N/256 + 1) x 1 x 1, block size 256x1x1

extern "C" __global__ void kernel_entry(float* pos, float* velocities, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads(); // Some threads will wait here while others skip
    }
    if (idx < N) {
        // Example velocity calculation using a simple linear relation
        velocities[idx] = pos[idx] * 0.1f;
    }
}
