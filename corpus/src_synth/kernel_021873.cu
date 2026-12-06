// task: Apply a repair function to specific genes of a float individual.
// injection_type: waw_data_race

// args:   indiv - pointer to the individual's gene array, repair_fn - function to apply repair, num_genes - number of genes in the individual
// bounds: num_genes > 0
// launch: grid-stride loop over genes

extern "C" __global__ void kernel_entry(float* indiv, float (*repair_fn)(float), int num_genes) {
    long long gene_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene_idx < num_genes) {
        indiv[gene_idx] = repair_fn(indiv[gene_idx]);
    }
}
