// task: PageRank power iteration step with damping factor (CSR, float)
// injection_type: oob_write

// args:   ptr_t: CSR row pointers, ind_t: CSR column indices, val_t: CSR values, out_t: output vector, in_t: input vector, damp_t: damping factor, n_t: number of nodes
// bounds: 0 <= ptr_t[i] < ptr_t[i+1] <= n for all i; ptr_t[n] = nnz; 0 <= ind_t[j] < n for all j; 0 <= val_t[j] <= 1; 0.0 < damp_t < 1.0; 0 <= in_t[i] <= 1 for all i
// launch: (block_size, grid_size) such that block_size * grid_size >= n

extern "C" __global__ void kernel_entry(char* ptr_t, char* ind_t, char* val_t, float* out_t, const float* in_t, float damp_t, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (long long j = ptr_t[idx]; j < ptr_t[idx+1]; ++j) {
        sum += val_t[j] * in_t[ind_t[j]];
    }
    out_t[idx + 1] = (1 - damp_t) + damp_t * sum; // Out-of-bounds write
}
