// task: PIC compute plasma frequency (float)
// injection_type: divergent_thread

// args:   rho: charge density per unit volume (float)
// bounds: grid size is at least 1x1x1
// launch: <launch contract>

#include <cuda_runtime.h>

__device__ float plasma_frequency(float rho, float epsilon) {
    return sqrt(rho / epsilon);
}

extern "C" __global__ void kernel_entry(float *out, const float *rho, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    out[idx] = plasma_frequency(rho[idx], epsilon);
}
