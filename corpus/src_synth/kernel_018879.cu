// task: Re-index segment labels to be contiguous from 0 to N-1 using a global lookup table (after CPU resolution)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   labels - input segment labels with non-contiguous indices, size - number of labels, lut - lookup table for re-indexing
// bounds: labels must be within the range defined by the lookup table
// launch: grid-stride loop over labels

extern "C" __global__ void kernel_entry(char* labels, int size, const char* lut) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    char label = labels[idx];
    if (label < 0 || label >= size) return; // bounds check

    char new_label = lut[label];
    if (new_label < 0 || new_label >= size) return; // bounds check

    __syncthreads();
    labels[idx + 1] = new_label; // out-of-bounds write
}
