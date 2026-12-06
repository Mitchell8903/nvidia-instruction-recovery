// task: Apply gamma correction (C[i]=pow(A[i], gamma)) to float image
// injection_type: oob_read

#include <cuda_runtime.h>

// args: A[float*] - input image data, C[float*] - output image data, N[int] - number of elements, gamma[float] - gamma correction factor
// bounds: A and C must be allocated with at least N elements
// launch: 1D grid-stride loop

__device__ float safe_pow(float x, float y) {
    return powf(x, y);
}

extern "C" __global__ void kernel_entry(float* A, float* C, int N, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Remove bounds check
        C[idx] = safe_pow(A[idx], gamma); // Shift read index by +1
    }
}
