// task: Perform a batched insertion into a ring buffer (int, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data(int): input data to insert, num_items(int): number of items, buffer(int[]): ring buffer, buffer_size(int): size of the ring buffer, head(int*): pointer to the head index, tail(int*): pointer to the tail index
// bounds: 0 <= num_items <= buffer_size, valid memory for in_data, buffer, head, and tail
// launch: grid-stride loop, variable block size

__device__ int modulo(int value, int modulus) {
    return (value % modulus + modulus) % modulus;
}

extern "C" __global__ void kernel_entry(const int* in_data, const int num_items, int* buffer, const int buffer_size, int* head, int* tail) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_items) return;

    // Calculate next position for the item
    int next_tail = modulo(*tail + 1, buffer_size);

    // Ensure there is space in the buffer
    while (*head == next_tail) {
        __syncthreads();
        next_tail = modulo(*tail + 1, buffer_size);
    }

    // Insert item into buffer
    *tail = next_tail;  // Move syncthreads here to introduce race
    __syncthreads();
    buffer[*tail] = in_data[idx];
}
