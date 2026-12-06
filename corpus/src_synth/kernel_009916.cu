// task: Filter MS/MS spectra by minimum number of unique fragment ions (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ spectra, 
    char* __restrict__ output,
    int* __restrict__ min_unique_ions_per_spectrum,
    int num_spectra,
    int max_num_fragments,
    int min_unique_ions
) {
    const int spectrum_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spectrum_idx >= num_spectra) {
        return;
    }

    long long fragment_start = 0;
    for (int i = 1; i <= max_num_fragments; ++i) {
        fragment_start += min_unique_ions_per_spectrum[i - 1];
    }

    int unique_ions = 0;
    for (int i = 0; i < max_num_fragments; ++i) {
        if (spectra[fragment_start + i] != 0.0f) {
            unique_ions++;
        }
    }

    if (threadIdx.x % 2 == 0 && unique_ions >= min_unique_ions) {
        output[spectrum_idx] = 1;
    } else {
        output[spectrum_idx] = 0;
    }
}
