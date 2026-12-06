// task: Align MS/MS spectra by their precursor m/z (float, sorting)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int compare_precursor_mz(float a, float b) {
    return (a > b) - (a < b);
}

extern "C" __global__ void kernel_entry(float* spectra, float* mzs, int n_spectra, float max_mz) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_spectra) return;

    int spectrum_length = 0;
    while (spectrum_length < 1024 && spectra[tid * 1024 + spectrum_length] != 0.0f) {
        spectrum_length++;
    }

    // Bubble sort on the current spectrum based on precursor m/z
    for (int i = 0; i < spectrum_length - 1; ++i) {
        for (int j = 0; j < spectrum_length - i - 1; ++j) {
            float mz_i = mzs[tid];
            float mz_j = mzs[tid];

            __syncthreads();
            if (threadIdx.x == 0) {
                mz_i = spectra[tid * 1024 + j];
                mz_j = spectra[tid * 1024 + j + 1];
            }

            int compare_result = compare_precursor_mz(mz_i, mz_j);
            if (compare_result > 0) {
                float temp = spectra[tid * 1024 + j];
                spectra[tid * 1024 + j] = spectra[tid * 1024 + j + 1];
                spectra[tid * 1024 + j + 1] = temp;
            }
        }
    }
}
