// task: Apply value increment/decrement mutation to int genes.
// injection_type: divergent_thread

extern "C" __global__ void kernel_entry(int* gene_ptr, int increment_value) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    __shared__ int shared_gene;
    shared_gene = gene_ptr[idx];
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        shared_gene += increment_value;
    }
    __syncthreads(); // Divergent barrier

    gene_ptr[idx] = shared_gene;
}
