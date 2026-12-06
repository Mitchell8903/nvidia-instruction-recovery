// task: Identify peptides with specific amino acid mutations (char, SNP database lookup)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptide_data - input peptide data array of chars
//         mutation_db  - database of SNPs as a char array
//         output       - output array to store the results
// bounds: peptide_data and mutation_db must be aligned, peptide_data length is multiple of 32, mutation_db length is a power of two
// launch: grid stride loop with shared memory for each block

__device__ bool checkMutation(const char* peptide, const char* db) {
    int mutations = 0;
    for (int i = 0; i < 16; ++i) {
        if (peptide[i] != db[i]) {
            mutations++;
        }
    }
    return mutations <= 2;
}

extern "C" __global__ void kernel_entry(char* peptide_data, char* mutation_db, bool* output, int num_peptides) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_peptides) return;

    const int shared_size = 16 * sizeof(char);
    __shared__ char shared_memory[shared_size];

    if (threadIdx.x < 16) {
        shared_memory[threadIdx.x] = peptide_data[idx * 32 + threadIdx.x];
    }

    bool result = checkMutation(shared_memory, mutation_db);
    output[idx] = result;
}
