// task: Uniform crossover on int8 chromosomes, using a random bitmask per gene.
// injection_type: oob_write

extern "C" __global__ void kernel_entry(int8_t* in, int8_t* out, int8_t* mask, int size, int pop_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < pop_size * size) {
        long long gene_index = tid % size;
        out[tid] = (in[tid] & ~mask[gene_index]) | ((~in[tid]) & mask[gene_index]);
        out[tid + 1] = 0; // Out-of-bounds write
    }
}
