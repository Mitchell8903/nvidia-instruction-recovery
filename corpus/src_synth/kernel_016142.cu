// task: Initialize 3D precipitation rate field to zero (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_precipRate: output 3D precipitation rate field, float pointers
// bounds: gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z elements in d_precipRate
// launch: 1D linear launch with sufficient threads to cover all elements

extern "C" __global__ void kernel_entry(float* d_precipRate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z) { // oob_read vulnerability
        d_precipRate[idx] = 0.0f;
    }
}
