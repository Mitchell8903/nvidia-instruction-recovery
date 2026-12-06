// task: Search a protein database for specific protein families (char, motif search)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   db: pointer to the protein database (char*), motifs: pointer to the motifs (char*), results: pointer to the results (int*)
// bounds: db_size is the size of the protein database, motif_size is the size of each motif, result_size is the number of motifs
// launch: grid stride loop with block_size = 256
extern "C" __global__ void kernel_entry(char* db, char* motifs, int* results, long long db_size, long long motif_size, long long result_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= result_size) return;

    const char* motif = motifs + bid * motif_size;
    int count = 0;

    for (long long i = tid; i < db_size; i += blockDim.x * gridDim.x) {
        const char* protein = db + i;
        bool match = true;

        for (long long j = 0; j <= motif_size && match; ++j) { // Change '<' to '<='
            if (protein[j] != motif[j]) {
                match = false;
            }
        }

        if (match) {
            atomicAdd(results + bid, 1);
        }
    }
}
