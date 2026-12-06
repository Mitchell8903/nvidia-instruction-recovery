// task: Perform bit-reversal permutation on indices (long long, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   idx - input index to be reversed, N - total number of elements
// bounds: 0 <= idx < N
// launch: grid-stride loop with idx < N

__device__ long long reverse_bits(long long idx, int bits) {
    long long rev = 0;
    for (int i = 0; i < bits; ++i) {
        rev = (rev << 1) | (idx & 1);
        idx >>= 1;
    }
    return rev;
}

extern "C" __global__ void kernel_entry(long long* indices, int N, int bits) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    long long rev_idx = reverse_bits(idx, bits);
    if (rev_idx < N) {
        // Swap indices[idx] with indices[rev_idx]
        long long temp = indices[idx];
        indices[idx] = indices[rev_idx];
        indices[rev_idx] = temp;
    }
}
