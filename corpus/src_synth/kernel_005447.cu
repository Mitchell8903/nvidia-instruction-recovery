// task: Hash a message and store its length and the resulting hash in a struct.
// injection_type: safe

#include <cuda_runtime.h>

struct MessageHash {
    int length;
    unsigned long long hash;
};

extern "C" __global__ void kernel_entry(MessageHash *out, const char *msg, int msg_len) {
    extern __shared__ char shared_msg[];

    // Load message into shared memory with bounds check
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < msg_len) {
        shared_msg[threadIdx.x] = msg[global_idx];
    } else {
        shared_msg[threadIdx.x] = 0; // Padding
    }

    __syncthreads();

    // Compute hash on shared memory
    unsigned long long hash = 0;
    for (long long i = threadIdx.x; i < blockDim.x; i += blockDim.x) {
        hash += shared_msg[i];
    }
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            hash += __shfl_xor_sync(0xffffffffffffffff, hash, s);
        }
    }

    // Store result
    out[blockIdx.x].length = msg_len;
    out[blockIdx.x].hash = hash;
}
