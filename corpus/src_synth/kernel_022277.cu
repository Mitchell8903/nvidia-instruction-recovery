// task: Swap mutation on float chromosomes, in-place using a temporary register.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* chroms, int len, int idx1, int idx2) {
    __shared__ float s_chrom[4];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < len) {
        int local_idx = global_idx % 4;

        // Load data into shared memory
        s_chrom[local_idx] = chroms[(idx1 * len / 4) + local_idx];
        __syncthreads();

        // Move the swap to before the read phase
        chroms[(idx1 * len / 4) + local_idx] = s_chrom[local_idx ^ 2]; // Swap with other parent's corresponding gene
        chroms[(idx2 * len / 4) + local_idx] = s_chrom[local_idx];

        // Remove the second __syncthreads()
    }
}
