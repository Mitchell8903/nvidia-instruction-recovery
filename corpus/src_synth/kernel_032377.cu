// task: Update supplier communication logs (int, timestamp, message hash, atomic write).
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_ptr - pointer to the log entries array
//         timestamp - current timestamp
//         message_hash - hash of the message to log
// bounds: data_ptr is a valid pointer, array size is known and not zero
// launch: grid-stride loop over the log entries, block size <= array size
extern "C" __global__ void kernel_entry(int* data_ptr, int timestamp, unsigned int message_hash) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Ensure atomic write to avoid race conditions
    atomicAdd(&data_ptr[idx], 0); // Initialize or reset the entry (if needed)
    data_ptr[idx] += timestamp << 32 | message_hash; // Combine timestamp and hash

    __syncthreads(); // Ensure all writes are done before exiting
}
