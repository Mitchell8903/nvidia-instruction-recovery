// task: Compute autocorrelations of residuals for time series regression (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   res[] - input array of residuals (size N), corr_out[] - output array for correlations (size N-1)
// bounds: N >= 2, res must be allocated on device and accessible from kernel
// launch: gridDim.x * blockDim.x * 2 == N

extern "C" __global__ void kernel_entry(float* res, float* corr_out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N - 1) {
        float sum = 0.0f;
        for (int i = 0; i <= idx; ++i) {
            sum += res[idx - i] * res[i];
        }
        __syncthreads(); // Move sync before write to introduce race
        corr_out[idx] = sum / (idx + 1);
    }
}
