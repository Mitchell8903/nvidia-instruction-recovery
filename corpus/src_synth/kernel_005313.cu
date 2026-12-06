// task: SHA-512 hash, N messages per grid, each message processed by a cooperative group.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   msg: Pointer to input messages, n_msg: Number of messages, out: Pointer to output hashes
// bounds: n_msg % blockDim.x == 0
// launch: gridDim.x * blockDim.x should be greater than or equal to the number of messages

__device__ __forceinline__
void sha512(const unsigned char* msg, size_t len, unsigned long long* out) {
    // Simplified SHA-512 kernel for demonstration purposes
    // Actual SHA-512 implementation would be much more complex and involve multiple rounds
    for (size_t i = 0; i < len; ++i) {
        out[0] += msg[i];
    }
}

extern "C" __global__
void kernel_entry(const unsigned char* msg, size_t n_msg, unsigned long long* out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + tid;

    if (bid >= n_msg) return;

    __shared__ unsigned char smem[64];
    if (tid < 64) {
        smem[tid] = msg[bid * 64 + tid];
    }

    sha512(smem, 64, out);
}
