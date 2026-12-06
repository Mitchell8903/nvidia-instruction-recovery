// task: RNA-seq expression quantification (int, count reads per gene)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* counts, int* genes, int* reads, int num_genes, int num_reads) {
    int gene_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene_id >= num_genes) return;

    int count = 0;
    for (int read_id = 0; read_id < num_reads; ++read_id) {
        if (reads[read_id] == genes[gene_id]) {
            atomicAdd(&counts[gene_id + 1], 1); // Out-of-bounds write
        }
    }
}
