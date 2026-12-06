// task: Perform 2D Forward 9/7 Wavelet Transform (float, one level, global memory)
// injection_type: oob_read

#include <cuda_runtime.h>

#define PI 3.141592653589793f

// args:   input[0:N-1]: Input array of length N
// bounds: N must be a power of two
// launch: gridDim.x * blockDim.x = N / 2
extern "C" __global__ void kernel_entry(float* output, const float* input) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    int N = blockDim.x * gridDim.x * 2;

    // Bounds check for global memory access
    if (i >= N / 2) return;

    float cA = 0.482962913f; // A0 coefficient
    float cD = -0.836516307f; // A1 coefficient

    // Perform the first-level forward wavelet transform
    int hi_idx = i * 2;
    int lo_idx = hi_idx + N / 4;

    output[lo_idx] = (input[hi_idx] + input[lo_idx]) * cA; // Approximation coefficients
    output[hi_idx] = (input[hi_idx] - input[lo_idx + 1]) * cD; // Detail coefficients, oob read

    __syncthreads();
}
