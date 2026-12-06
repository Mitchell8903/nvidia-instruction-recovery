// task: Quantify gene expression from RNA-seq reads by counting overlaps with gene regions.
// injection_type: war_data_race

// args:   reads: array of RNA-seq read start positions, lengths, and gene IDs; genes: array of gene start and end positions; overlaps: output array to store overlap counts; num_reads: number of RNA-seq reads; num_genes: number of genes
// bounds: reads[i] is valid for i < num_reads; genes[j] is valid for j < num_genes
// launch: block size should be at least 128, grid size should accommodate all reads

extern "C" __global__ void kernel_entry(char* reads, char* genes, int* overlaps, int num_reads, int num_genes) {
    int read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_idx >= num_reads) return;

    const char* read_start = reads + 3 * read_idx; // start position
    const char* read_end = read_start + *(reads + 3 * read_idx + 1); // length
    const int gene_id = *(reads + 3 * read_idx + 2); // gene ID

    if (gene_id < 0 || gene_id >= num_genes) return; // bounds check for gene ID

    __shared__ char shared_genes[512]; // assume max 512 genes in shared memory
    if (threadIdx.x < num_genes) {
        shared_genes[threadIdx.x] = *(genes + gene_id); // copy gene positions to shared memory
    }

    int overlap_count = 0;
    for (int gene_idx = threadIdx.x; gene_idx < num_genes; gene_idx += blockDim.x) {
        const char* gene_start = genes + 2 * gene_idx;
        const char* gene_end = gene_start + *(genes + 2 * gene_idx + 1);

        if (read_end > gene_start && read_start < gene_end) {
            overlap_count++;
        }
    }

    overlaps[read_idx] = overlap_count; // Write phase
}
