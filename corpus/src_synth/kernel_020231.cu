// task: Compute autocorrelation function of velocity for diffusion (float, time series data)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* velocity,   // [in] Velocity data array
    float* autocorr,  // [out] Autocorrelation function result array
    int N             // [in] Length of the velocity time series
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    float corr = 0.0f;
    for (int lag = 0; lag <= tid; ++lag) {
        corr += velocity[tid - lag] * velocity[lag];
    }
    autocorr[tid] = corr / (tid + 1);
}
