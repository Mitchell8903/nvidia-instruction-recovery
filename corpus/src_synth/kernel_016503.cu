// task: Consolidate block-local event queues into a global unordered list (atomic append)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   queue_ptr - pointer to the global event queue
//         queue_size - size of the global event queue
//         local_queue - block-local event queue
//         queue_index - index in the global event queue to start appending from
// bounds: queue_ptr and local_queue are valid pointers; queue_size is non-negative; queue_index is within the global queue bounds
// launch: grid-stride loop, each thread appends its local queue to the global queue

extern "C" __global__ void kernel_entry(char* queue_ptr, int queue_size, char* local_queue, int local_size, int queue_index) {
    extern __shared__ char shared_memory[];

    // Initialize shared memory
    for (int i = threadIdx.x; i < local_size; ++i) {
        shared_memory[i] = local_queue[i];
    }
    __syncthreads();

    // Append to global queue using atomic operations
    int offset = atomicAdd((int*)(queue_ptr + sizeof(int)), local_size);
    if (offset >= queue_index && offset < queue_index + local_size) {
        for (int i = 0; i <= local_size; ++i) { // Change from '<' to '<='
            queue_ptr[offset + i] = shared_memory[i];
        }
    }
}
