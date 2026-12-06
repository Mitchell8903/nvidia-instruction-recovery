// task: Create a sparse representation of MS/MS spectra (float, COO format conversion)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   spectra_data: input data in MS/MS format, n_peaks: number of peaks, output_indices: indices for COO format, output_values: values for COO format
// bounds: spectra_data is a 2D array where each row represents a spectrum with at least 3 columns (mz, intensity, charge)
// launch: gridDim.x * blockDim.x >= n_peaks

extern "C" __global__ void kernel_entry(float* spectra_data, int n_peaks, long long* output_indices, float* output_values) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n_peaks) {
        // Accessing the input data safely
        int spectrum_index = idx / 3; // Each spectrum has at least 3 columns: mz, intensity, charge
        int peak_index_within_spectrum = idx % 3;
        
        if (peak_index_within_spectrum == 1) { // Only consider intensities for non-zero values
            output_indices[idx] = static_cast<long long>(spectrum_index);
            output_values[idx] = spectra_data[idx]; // Removed atomicAdd to introduce WAW race
        }
    }
}
