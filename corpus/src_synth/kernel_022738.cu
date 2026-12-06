// task: Apply clamping boundary conditions (double) to positions and re-check velocities for zeroing.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - pointer to position array [double], vel - pointer to velocity array [double]
// bounds: pos[i] in [-1.0, 1.0], vel[i] >= -1.0
// launch: grid-stride loop, block size multiple of 32

__device__ void clamp(double& val) {
    if (val < -1.0) val = -1.0;
    else if (val > 1.0) val = 1.0;
}

extern "C" __global__ void kernel_entry(double* pos, double* vel, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        clamp(pos[i]);
        if (threadIdx.x % 2 == 0 && vel[i] == 0.0) pos[i] = 0.0; // Re-check for zeroing
    }
}
