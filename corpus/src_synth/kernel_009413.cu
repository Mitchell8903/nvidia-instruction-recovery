// task: Filter peptide matches based on false discovery rate (FDR) scores.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   matches: input array of FDR scores; n_matches: number of matches
// bounds: 0 <= matches[i] <= 1 for all i, n_matches > 0
// launch: grid-stride loop, block size must be at least n_matches

extern "C" __global__ void kernel_entry(float* matches, int n_matches) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n_matches) { // Out-of-bounds write vulnerability
        // No shared memory needed for this simple operation
        // Perform the FDR filtering logic here
        // For example, keep only the matches with an FDR score less than 0.1
        if (matches[idx] >= 0.1f) {
            matches[idx] = -1.0f; // Mark as rejected
        }
    }
}
