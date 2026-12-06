// task: Adjust image contrast (C[i]=A[i]*B) for float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input image data, B - adjustment factor, C - output image data
// bounds: A and C are of equal size, B is a single value
// launch: 1D grid with threads per block equal to the size of the image

__device__ float adjust_contrast(float val, float factor) {
    return val * factor;
}

extern "C" __global__ void kernel_entry(float* A, float B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injection: Change "<" to "<="
        C[idx] = adjust_contrast(A[idx], B);
    }
}
