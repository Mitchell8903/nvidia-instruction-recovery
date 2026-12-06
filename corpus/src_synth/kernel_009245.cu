// task: Trim adapter sequences from a batch of reads, in-place modification.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to an array of char* where each read is stored, 
//           lengths: Pointer to an array of int storing the lengths of each read,
//           adapter: Pointer to a char containing the adapter sequence,
//           max_length: Maximum length of reads and adapter, must be >= 32
// bounds: input contains valid pointers to arrays of length batch_size.
// launch: Grid stride loop with block size (1, 1, 1), grid size (batch_size, 1, 1)
extern "C" __global__ void kernel_entry(char** input, int* lengths, char adapter, int max_length) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long global_id = static_cast<long long>(bid) * blockDim.x + tid;

    if (global_id >= max_length) return;

    char* read = input[bid];
    int len = lengths[bid];

    if (read[len - 1] != adapter) {
        return;
    }

    while (len > 0 && read[len - 1] == adapter) {
        --len;
    }

    read[len] = '\0';
    lengths[bid] = len;

    // Injected vulnerability: Remove the __syncthreads() to introduce a raw race
}
