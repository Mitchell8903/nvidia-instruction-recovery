// task: AES-256 GCM encrypt N blocks (thread block computes partial tag)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input data blocks, out - output encrypted data blocks, tag - partial GCM tags
// bounds: N must be a multiple of the block size (e.g., 16 for AES-256)
// launch: gridDim.x * blockDim.x must be at least N
extern "C" __global__ void kernel_entry(char* in, char* out, char* tag) {
    extern __shared__ char shared_memory[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int n = bid + tid;

    // Bounds check for global memory access (removed)
    // if (n >= N) return;

    // Copy input block to shared memory
    shared_memory[tid] = in[n];  // Out-of-bounds read: accessing beyond the end of 'in'
    __syncthreads();

    // Perform AES-256 encryption and GCM tag computation on the shared block
    // This is a simplified example, actual implementation would be more complex
    out[n] = shared_memory[tid];  // Placeholder for actual encryption
    tag[bid] += shared_memory[tid];  // Placeholder for partial tag computation

    __syncthreads();
}
