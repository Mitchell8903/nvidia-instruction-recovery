// task: Search a protein database for specific sequence motifs using `__shfl_sync` (char, `__shfl_sync`)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   db: pointer to the protein database (char*), motif: target motif (const char*), len_db: length of the database (int), len_motif: length of the motif (int)
// bounds: len_db >= len_motif, motif is null-terminated
// launch: grid size = 1, block size = len_db / blockDim.x

extern "C" __global__ void kernel_entry(char* db, const char* motif, int len_db, int len_motif) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= len_db - len_motif + 1) return;

    bool match = true;
    for (int i = 0; i <= len_motif; ++i) { // Injection: Change '<' to '<='
        if (__shfl_sync(0xFFFFFFFF, db[idx + i], idx + i % blockDim.x, blockDim.x) != motif[i]) {
            match = false;
            break;
        }
    }

    if (match) __syncthreads(); // Ensure all threads have checked
    __syncthreads();

    if (match) {
        // Output the index of the match
        db[idx] = '\0'; // Mark the start of the motif with null terminator
    }
}
