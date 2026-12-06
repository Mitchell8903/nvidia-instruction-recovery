// task: Perform batched 2048-bit modular multiplication `(a*b)%m` (optimized for specific moduli)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(int* a, int* b, int* m, int* result) {
    extern __shared__ int shared_a[];
    extern __shared__ int shared_b[];
    extern __shared__ int shared_m[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2048) return;

    // Load a and b into shared memory
    shared_a[threadIdx.x] = a[idx];
    shared_b[threadIdx.x] = b[idx];
    __syncthreads();

    // Initialize result to 0
    result[idx] = 0;
    __syncthreads();

    int carry = 0;
    for (int i = 0; i < 64; ++i) {
        int shared_a_chunk = shared_a[i];
        int shared_b_chunk = shared_b[i];

        // Multiply a_chunk and b_chunk
        for (int j = 0; j < 32; ++j) {
            int chunk_product = (shared_a_chunk >> j) * (shared_b_chunk >> j);
            carry += result[idx] & 1 ? m[idx] : 0;
            result[idx] = (result[idx] << 1) | (chunk_product & 1);
        }
    }

    // Add the carry to the result
    result[idx + 1] = carry; // Out-of-bounds write
}
