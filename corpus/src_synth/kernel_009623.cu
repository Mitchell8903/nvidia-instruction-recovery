// task: Apply a Blackman window function to MS spectra for FFT (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float blackman_window(int n, int N) {
    return 0.42f - 0.5f * cos(2 * M_PI * n / (N - 1)) + 0.08f * cos(4 * M_PI * n / (N - 1));
}

extern "C" __global__ void kernel_entry(float* spectra, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Change this to introduce out-of-bounds write
        output[idx] = blackman_window(idx, N);
    }
}
