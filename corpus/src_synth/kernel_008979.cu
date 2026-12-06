// task: Filter out low-complexity regions from protein sequence (char, out-of-place, entropy-based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   seq: input protein sequence, len: length of the sequence
// bounds: len > 0 and a multiple of blockDim.x * gridDim.x
// launch: gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(char* seq, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        char curr = seq[idx];
        if ((curr == 'A' || curr == 'T') && ((idx > 0 && seq[idx - 1] == 'A') || (idx < len - 1 && seq[idx + 1] == 'A'))) {
            seq[idx] = '*'; // WAW race here
        }
    }
}
