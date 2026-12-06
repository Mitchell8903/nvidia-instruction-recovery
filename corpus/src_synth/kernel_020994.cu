// task: Integrate particle positions using Euler method (float, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - pointer to particle positions [in/out], dt - time step [float]
// bounds: none
// launch: grid-stride loop, one thread per position
extern "C" __global__ void kernel_entry(float* pos, float dt) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    if (threadIdx.x < 128) { __syncthreads(); } // Introduce barrier divergence
    pos[index] += dt * pos[index];
}
