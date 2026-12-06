// task: Calculate the average number of peaks per MS/MS spectrum (int, batched average)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int count_peaks(int* spectra, int n_spectra, int spectrum_length) {
    int peak_count = 0;
    for (int i = 1; i <= spectrum_length - 2; ++i) { // Change "<" to "<="
        if (spectra[i] > spectra[i - 1] && spectra[i] > spectra[i + 1]) {
            ++peak_count;
        }
    }
    return peak_count;
}

extern "C" __global__ void kernel_entry(int* spectra, int* output, int n_spectra, int spectrum_length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_spectra) {
        int local_peak_count = count_peaks(&spectra[idx * spectrum_length], 1, spectrum_length);
        atomicAdd(output + blockIdx.x, local_peak_count);
    }
}
