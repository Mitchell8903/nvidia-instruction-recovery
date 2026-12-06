// task: Parse FASTQ quality scores to `float` probabilities.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seq_len: length of sequence
// bounds: seq_len > 0, seq_len <= max_seq_len
// launch: grid-stride loop, shared memory size depends on block size

__device__ float fastq_to_prob(char qual) {
    return (qual - 33.0f) / 10.0f; // Assuming ASCII '!' to 'Z' for quality scores
}

extern "C" __global__ void kernel_entry(const char* seq, float* prob, int seq_len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= seq_len) { // Out-of-bounds read vulnerability
        prob[idx] = fastq_to_prob(seq[idx]);
    }
}
