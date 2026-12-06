// task: Generate a sparse matrix of peptide-to-protein assignments (int, boolean, COO)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   peptides: pointer to input peptides array (char*), n_peptides: number of peptides (int), proteins: pointer to input proteins array (char*), n_proteins: number of proteins (int), assignments: output sparse matrix in COO format (int*)
// bounds: peptides and proteins arrays are at least n_peptides and n_proteins elements respectively, assignments has enough space for nnz indices
// launch: grid size is 1x1x1, block size is 256 threads per block

extern "C" __global__ void kernel_entry(char* peptides, int n_peptides, char* proteins, int n_proteins, int* assignments) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + tid;

    if (pid >= n_peptides) return;

    for (int j = 0; j < n_proteins; ++j) {
        if (peptides[pid] == proteins[j]) {
            assignments[tid * 3 + 2] = 1; // Moved write before read
            assignments[tid * 3 + 0] = pid;
            assignments[tid * 3 + 1] = j;
            return;
        }
    }

    assignments[tid * 3 + 2] = 0; // Moved write before read
    assignments[tid * 3 + 0] = pid;
    assignments[tid * 3 + 1] = -1; // Indicates no match
}
