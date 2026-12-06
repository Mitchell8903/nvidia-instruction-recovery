// task: Calculate Hanning window coefficients and apply to half frame
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - number of elements in the window (odd), data_in - input signal, window_out - output windowed signal
// bounds: N must be odd, data_in and window_out must be at least N/2 + 1 elements long
// launch: grid-stride loop with block size equal to or less than N/2

__device__ float hanning(float n, int N) {
    return 0.5f * (1.0f - cos(2.0f * M_PI * n / (N - 1)));
}

extern "C" __global__ void kernel_entry(int N, const float* data_in, float* window_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2 + 1) return;

    int n = static_cast<int>(idx);
    window_out[idx] = data_in[n + 1] * hanning(n, N); // Out-of-bounds read

    __syncthreads();
}
