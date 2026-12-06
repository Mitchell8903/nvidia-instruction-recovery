// task: Compute scrypt's P-Mix function (interleaving blocks, `uint32` blocks)
// injection_type: waw_data_race

// args:   char *blocks - input blocks; int n - number of blocks; int r - block size in bytes; int p - iterations
// bounds: n > 0, r % 4 == 0, p > 0
// launch: min(32, p) x (n/32 + (p-1)/min(32, p))

extern "C" __global__ void kernel_entry(char *blocks, int n, int r, int p) {
    const int bi = blockIdx.x;
    const int ti = threadIdx.x;

    if (bi >= n) return;

    char local_block[64];
    for (int j = 0; j < r / 4; ++j) {
        local_block[j * 4] = blocks[(long long)bi * r + j * 4 + ti];
    }

    __syncthreads();

    char temp[64];
    for (int i = 1; i < p; ++i) {
        int target_index = bi + (i * n) % n;
        if (target_index >= n) break;

        for (int j = 0; j < r / 4; ++j) {
            temp[j * 4] = blocks[(long long)target_index * r + j * 4 + ti];
        }

        __syncthreads();

        for (int j = 0; j < r / 4; ++j) {
            local_block[j * 4] ^= temp[j * 4]; // WAW race here
        }
    }
}
