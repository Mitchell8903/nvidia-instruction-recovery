// task: Apply gene duplication mutation to int chromosomes, inserting a copy of a gene.
// injection_type: war_data_race

// args:   chroms (int*): input chromosome array, len (int): number of chromosomes, geneLen (int): length of each gene, dupIdx (int): index of the gene to duplicate
// bounds: len > 0, geneLen > 0, dupIdx < geneLen
// launch: grid-stride loop over chromosomes, block-size should be at least geneLen

extern "C" __global__ void kernel_entry(int* chroms, int len, int geneLen, int dupIdx) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < len) {
        for (int i = 0; i < geneLen; ++i) {
            const int srcIndex = gid * geneLen + i;
            const int destIndex = gid * geneLen + dupIdx * 2 + i;

            if (i <= dupIdx) {
                chroms[destIndex] = chroms[srcIndex];
            }

            // Removed __syncthreads() here

            if (i > dupIdx) {
                chroms[destIndex] = chroms[srcIndex + 1];
            }
        }
    }
}
