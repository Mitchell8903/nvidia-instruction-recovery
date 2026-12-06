// task: Batched field inversion (A^-1) over GF(p) for P-256, out-of-place.
// injection_type: oob_write

// args:   A - input matrix of size 64x64 elements in GF(2^256)
// bounds: none
// launch: grid stride loop, no shared memory

extern "C" __global__ void kernel_entry(char *A, int p) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 64 || col >= 64) return;

    // Perform field inversion using a simple algorithm
    for (int i = 0; i <= p - 1; ++i) {  // Introduce out-of-bounds write by changing '<' to '<='
        A[row * 64 + col] = (A[row * 64 + col] * (char)(p - 1)) % p;
    }
}
