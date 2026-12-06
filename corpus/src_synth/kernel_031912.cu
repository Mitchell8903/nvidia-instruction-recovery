// task: Compute the maximum queue length at each intersection entry (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   queue_lengths: input array of queue lengths, int* - bounds: [0, N-1]
// launch: grid-stride loop over all indices; N > 0

extern "C" __global__ void kernel_entry(int* queue_lengths, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= N) return;

    // Initialize shared memory
    __shared__ int max_queue_length;
    if (threadIdx.x == 0) max_queue_length = -1; // initialize to a small value
    __syncthreads();

    // Load global memory into shared memory
    if (index < N) {
        if (queue_lengths[index] > max_queue_length) {
            max_queue_length = queue_lengths[index];
        }
    }
    __syncthreads();

    // Reduce to find the maximum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && index < N) {
            max_queue_length = max(max_queue_length, queue_lengths[index]);
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (threadIdx.x == 0) {
        queue_lengths[index] = max_queue_length;
    }
}
