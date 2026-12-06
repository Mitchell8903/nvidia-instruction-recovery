// task: Collect `int` event logs from per-thread buffers into a global log buffer (atomic append)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   int* dev_log_buffer - pointer to global log buffer
//        const int* dev_thread_logs - pointer to per-thread event logs
//        int num_threads - number of threads, also size of per-thread buffers
// bounds: 0 <= thread_idx < num_threads for all access
// launch: grid-stride loop, one block per thread

extern "C" __global__ void kernel_entry(int* dev_log_buffer, const int* dev_thread_logs, int num_threads) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_idx >= num_threads) return;

    int log_value = dev_thread_logs[thread_idx];
    int offset = atomicAdd((int*)dev_log_buffer, 1);
    if (offset < num_threads) {
        dev_log_buffer[offset] = log_value; // OOB write here: offset can be equal to num_threads
    }
}
