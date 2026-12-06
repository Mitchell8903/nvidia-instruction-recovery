// task: Keccak-512 squeeze phase for N bytes from state per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state - shared memory pointer to 200-byte state, out - output buffer pointer
// bounds: state must be at least 200 bytes, out must have enough space for N bytes
// launch: threads per block = 64, blocks per grid determined by N and device capability

extern "C" __global__ void kernel_entry(char* state, char* out) {
    const int thread_id = threadIdx.x;
    const int block_size = blockDim.x;

    // Initialize shared memory
    extern __shared__ char shared_state[];
    if (thread_id < 200) {
        shared_state[thread_id] = state[thread_id];
    }
    __syncthreads();

    // Squeeze phase: Keccak-512 squeezing N bytes from the state
    int offset = thread_id;
    while (offset < 64 * block_size) {
        if (offset + threadIdx.x <= 200) { // Injection: change '<' to '<='
            out[offset] = shared_state[offset];
        }
        __syncthreads();
        offset += blockDim.x;
    }
}
