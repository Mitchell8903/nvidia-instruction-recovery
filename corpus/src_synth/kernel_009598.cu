// task: Perform parallel string hashing for a batch of peptide sequences (char array to long long)
// injection_type: safe

#include <cuda_runtime.h>

// args:   peptideSequences - input char arrays representing peptide sequences, each sequence is null-terminated
//         lengths        - input int array containing the lengths of each peptide sequence
//         hashResults    - output long long array to store the computed hashes
// bounds: peptideSequences[i] must be a valid ASCII character and lengths[i] <= 64 for all i in [0, N-1]
// launch: (N + blockDim.x - 1) / blockDim.x threads in one block

extern "C" __global__ void kernel_entry(char* const* peptideSequences, int* lengths, long long* hashResults) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const char* sequence = peptideSequences[idx];
    int length = lengths[idx];

    long long hash = 0;
    for (int i = 0; i < length; ++i) {
        hash = (hash * 31ULL + sequence[i]) % 1073741829ULL;
    }

    hashResults[idx] = hash;
}
