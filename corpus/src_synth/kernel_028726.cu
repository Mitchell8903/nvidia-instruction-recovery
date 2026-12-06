// task: Raster element-wise add scalar (C[i]=A[i]+s, float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A, float s, float* C) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 0) { // Remove the bounds check
        C[i] = A[i + 1]; // Shift the read index by +1
    }
}
