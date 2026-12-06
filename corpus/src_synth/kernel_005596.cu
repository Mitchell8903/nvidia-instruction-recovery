// task: AES-128 GCM decrypt N blocks (low-latency, single block at a time)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   key: 16-byte encryption key
// bounds: key is a 16-byte array, no bounds checking on data beyond input size
// launch: one thread per block, grid stride loop over blocks

extern "C" __global__ void kernel_entry(const unsigned char *data_in, const unsigned char *tag_in, unsigned char *data_out, const unsigned long long *ivs, const unsigned char *key) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    unsigned char block[16];
    if (tid < 16) {
        block[tid] = data_in[bid * 16 + tid]; // Original line
        // block[tid] = data_in[bid * 16 + tid + 1]; // Injected out-of-bounds read
    }
    __syncthreads();

    // AES-128-GCM decryption logic here
    // Placeholder for actual GCM decryption implementation

    if (tid < 16) {
        data_out[bid * 16 + tid] = block[tid];
    }
}
