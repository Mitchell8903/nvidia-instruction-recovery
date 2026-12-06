// task: Parallel search for N-mers (N=2,3,4) in packed sequences (`unsigned int`, bitmask comparison)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(unsigned int* d_seq_packed, int seq_len, int N) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= seq_len) return;

    for (int i = 0; i <= seq_len - N; ++i) {
        unsigned int nmer = 0;
        for (int j = 0; j < N; ++j) {
            nmer |= ((d_seq_packed[i + j] >> (2 * (N - j - 1))) & 0x3);
        }
        // Process n-mer, e.g., check against a target
    }
}
