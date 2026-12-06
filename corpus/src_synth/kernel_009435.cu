// task: Filter reads that are hard-clipped at both ends.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - Input data array
// bounds: input must be a 2D array with dimensions [num_reads][read_length]
// launch: Grid stride loop over reads, block size determines read length

__device__ int is_hard_clipped(float value) {
    return value == -1.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int num_reads, int read_length) {
    const int read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_idx >= num_reads) return;

    const int read_start = read_idx * read_length;
    bool hard_clipped = true;

    for (int i = 0; i <= read_length; ++i) { // One past the end
        if (!is_hard_clipped(input[read_start + i])) {
            hard_clipped = false;
            break;
        }
    }

    if (hard_clipped) {
        for (int i = 0; i < read_length; ++i) {
            output[read_start + i] = input[read_start + i];
        }
    } else {
        // Mark as not hard-clipped by setting to a special value
        output[read_start + read_length - 1] = -2.0f;
    }
}
