// task: Apply a quality filter to variants in a VCF block based on `QUAL` field.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* qual, char** variants, int* filter_flags, int n_variants) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_variants) return;

    // Bounds check
    if (qual[idx] < 0.0f || qual[idx] > 100.0f) {
        filter_flags[idx] = 0; // Filter variants with invalid QUAL values
    } else {
        filter_flags[idx] = 1; // Keep other variants
    }
}
