// task: Boundary mutation on float genes, setting gene values to min/max boundary.
// injection_type: waw_data_race

// args:   in_genes(in): input genes, out_genes(out): output genes, min_bound(float): minimum boundary, max_bound(float): maximum boundary
// bounds: none
// launch: [1] grid stride loop

extern "C" __global__ void kernel_entry(float* in_genes, float* out_genes, float min_bound, float max_bound) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeof(in_genes) / sizeof(float)) {
        float gene_value = in_genes[idx];
        if (gene_value < min_bound) {
            out_genes[idx] = min_bound; // WAW data race here
        } else if (gene_value > max_bound) {
            out_genes[idx] = max_bound; // WAW data race here
        } else {
            out_genes[idx] = gene_value;
        }
    }
}
