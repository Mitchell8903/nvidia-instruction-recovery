// task: Filter MS1 scans based on precursor ion intensity (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   scan_data: pointer to array of MS1 scan data (float)
//         precursor_intensities: pointer to array of precursor ion intensities (float)
//         output_mask: pointer to output mask (int)
//         num_scans: number of scans (int)
// bounds: scan_data and precursor_intensities have at least num_scans elements
// launch: 1D grid-stride loop, block size divisible by 32

extern "C" __global__ void kernel_entry(float* scan_data, float* precursor_intensities, int* output_mask, int num_scans) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_scans) return;

    float intensity = precursor_intensities[idx + 1]; // Out-of-bounds read
    if (intensity > 100.0f) { // Example threshold
        output_mask[idx] = 1; // Keep scan
    } else {
        output_mask[idx] = 0; // Discard scan
    }
}
