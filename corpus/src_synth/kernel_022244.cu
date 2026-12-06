// task: Apply inversion mutation to a segment of float chromosomes.
// injection_type: safe

#include <cuda_runtime.h>

// args:   chromo: input/output chromosome array of floats
// bounds: chromo is at least length n, where n > 0
// launch: grid-stride loop over each element

__device__ void invert_segment(float* chromo, int start, int end) {
    if (start < end) {
        for (; start < end; ++start) {
            chromo[start] = -chromo[start];
        }
    } else {
        for (; start > end; --start) {
            chromo[start] = -chromo[start];
        }
    }
}

extern "C" __global__ void kernel_entry(float* chromo, int n, int inversion_start, int inversion_end) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && idx >= inversion_start && idx <= inversion_end) {
        chromo[idx] = -chromo[idx];
    }
}
