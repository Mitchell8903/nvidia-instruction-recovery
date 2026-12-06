// task: Point-wise vector square (B[i]=A[i]*A[i]) for seismic traces, single precision
// injection_type: safe

// args:   A - input float array, B - output float array, N - number of elements in arrays
// bounds: N must be divisible by 256 and non-zero
// launch: grid size should be (N + 255) / 256; block size must be 256

#include <cuda_runtime.h>

__device__ float square(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        B[idx] = square(A[idx]);
    }
}
