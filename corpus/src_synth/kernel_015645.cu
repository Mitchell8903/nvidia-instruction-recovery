// task: Evaluate shortwave `float` reflection from aerosols.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: input float array representing aerosol properties, b: output float array for reflectance values
// bounds: a is at least size gridDim.x * blockDim.x, b has at least size gridDim.x * blockDim.x
// launch: gridDim.x * blockDim.x must be even

__device__ float reflection(float a) {
    // Simplified model for shortwave reflection from aerosols
    return 0.1f + 0.05f * a;
}

extern "C" __global__ void kernel_entry(const float* a, float* b) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;

    // Bounds check removed
    b[idx] = reflection(a[idx + 1]); // Shift read index by +1

    __syncthreads();
}
