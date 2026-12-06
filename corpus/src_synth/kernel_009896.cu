// task: Filter PSMs by minimum peptide confidence score from an external model (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* psms, float* confidences, int* valid_indices, int num_psms, float min_confidence) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= num_psms) return;  // Removed bounds guard
    if (confidences[idx] < min_confidence) {
        valid_indices[idx] = 0;
    } else {
        valid_indices[idx] = 1;
    }
}
