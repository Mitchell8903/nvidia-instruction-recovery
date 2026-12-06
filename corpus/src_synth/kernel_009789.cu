// task: Filter PSMs by minimum number of distinct fragment ions matched (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   filtered_psms: Output array of indices of PSMs that meet the minimum fragment ion count
//         psm_indices: Input array of PSM indices
//         fragment_counts: Input array of fragment ion counts for each PSM
//         min_count: Minimum number of distinct fragment ions required for a PSM to be included in the output
// bounds: filtered_psms must have at least as many elements as there are indices in psm_indices
// launch: grid size should match the number of PSMS, block size can be 1
extern "C" __global__ void kernel_entry(int* filtered_psms, int* psm_indices, int* fragment_counts, int min_count) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < gridDim.x) {
        if (fragment_counts[index] >= min_count) {
            filtered_psms[index] = psm_indices[index]; // Out-of-bounds write
        } else {
            filtered_psms[index] = -1; // Invalid index
        }
    }
}
