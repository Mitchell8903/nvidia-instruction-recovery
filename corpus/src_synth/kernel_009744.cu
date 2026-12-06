// task: Compute the spectral variance for MS/MS spectra (float, mean subtraction, sum)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   spectra - input array of MS/MS spectra, n_spectra - number of spectra, n_peaks - number of peaks per spectrum
// bounds: n_spectra > 0, n_peaks > 0
// launch: gridDim.x = ceil(n_spectra / blockDim.x)

extern "C" __global__ void kernel_entry(float* spectra, int n_spectra, int n_peaks) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_spectra) return;

    float sum = 0.0f;
    for (int i = 0; i < n_peaks; ++i) {
        const long long peak_idx = idx * n_peaks + i;
        // Out-of-bounds read vulnerability: remove bounds check
        // if (peak_idx >= n_spectra * n_peaks) break;
        sum += spectra[peak_idx];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        spectra[idx] = shared_sum[0];
    }
}
