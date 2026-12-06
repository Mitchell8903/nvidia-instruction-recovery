// task: Count unique k-mers in a sequence using bitsets (for small K).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seq (input sequence), n (sequence length), k (k-mer size), result (output array)
// bounds: 0 <= seq[i] < 4 for all i, 1 <= k <= 16, 0 <= n <= 1024 * 1024
// launch: grid_size * block_size = ceil(n / k)

extern "C" __global__ void kernel_entry(const char* seq, int n, int k, unsigned long long* result) {
    __shared__ unsigned long long shared_mask[32];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    if (tid == 0) {
        shared_mask[tid] = 0;
    }
    __syncthreads();

    for (int i = bid * blockDim.x + tid; i < n; i += blockDim.x) {
        unsigned long long bitset = 0;
        for (int j = 0; j < k; ++j) {
            bitset <<= 2;
            bitset |= seq[i - j] & 3u; // Convert char to 2-bit index
        }
        shared_mask[tid] |= bitset;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) { // Injected divergent_thread vulnerability
            shared_mask[tid] |= shared_mask[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicOr(result, shared_mask[0]);
    }
}
