// task: Compute peptide collision cross-section (CCS) values from sequence (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seq_in: input peptide sequence as float array, len: length of the sequence
// bounds: len > 0
// launch: grid-stride loop, one thread per element

__device__ float compute_ccs(float value) {
    // Example CCS calculation (placeholder)
    return value * value; // Placeholder operation
}

extern "C" __global__ void kernel_entry(const float* seq_in, float* ccs_out, int len) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= len) return;
    
    ccs_out[index + 1] = compute_ccs(seq_in[index]); // OOB WRITE
}
