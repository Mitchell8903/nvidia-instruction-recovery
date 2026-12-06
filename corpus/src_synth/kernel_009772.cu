// task: Filter out MS/MS spectra with a high proportion of unassigned peaks (float, sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   spectra_data: pointer to the input data array of floats
//         spectrum_counts: number of elements in each spectrum (int)
//         num_spectra: total number of spectra (int)
// bounds: 0 <= i < num_spectra, 0 <= j < spectrum_counts[i]
// launch: At least one block per spectrum; each thread processes one peak
extern "C" __global__ void kernel_entry(float* spectra_data, int* spectrum_counts, int num_spectra) {
    int spec_idx = blockIdx.x;
    int peak_idx = threadIdx.x;

    if (spec_idx >= num_spectra || peak_idx >= spectrum_counts[spec_idx]) {
        return;
    }

    float* spectrum = spectra_data + (long long)spectrum_counts[0] * spec_idx;
    int count = spectrum_counts[spec_idx];

    // Filter out peaks with high proportion of unassigned peaks
    if (peak_idx < count - 1) {
        if (spectrum[peak_idx] == 0.0f && spectrum[peak_idx + 1] > 0.0f) {
            spectrum[peak_idx] = spectrum[peak_idx + 1];
            spectrum[peak_idx + 1] = 0.0f;
        }
    }
}
