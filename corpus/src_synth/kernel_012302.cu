// task: Batched deduplication of int arrays, using dynamic parallelism for hierarchical processing.
// injection_type: divergent_thread

// args:   input: Pointer to the input array, output: Pointer to the output array, sizes: Pointer to the sizes of each batch, num_batches: Number of batches in the input
// bounds: The input arrays are not empty and each has a size less than or equal to 1024.
// launch: Launch with at least one block per batch. Each block processes one batch.

extern "C" __global__ void kernel_entry(int* input, int* output, int* sizes, int num_batches) {
    const int batch_id = blockIdx.x;
    if (batch_id >= num_batches) return;

    const int batch_size = sizes[batch_id];
    const int* in_batch = &input[0];
    int* out_batch = &output[0];

    __shared__ int shared_buffer[1024];
    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        shared_buffer[i] = in_batch[i];
    }
    __syncthreads();

    int write_index = 0;
    if (threadIdx.x == 0) { // Divergent barrier
        __syncthreads();
    }

    for (int i = threadIdx.x; i < batch_size; i += blockDim.x) {
        bool is_unique = true;
        for (int j = 0; j < i; ++j) {
            if (shared_buffer[j] == shared_buffer[i]) {
                is_unique = false;
                break;
            }
        }
        if (is_unique && i > 0) {
            out_batch[write_index++] = shared_buffer[i];
        } else if (i == 0) {
            out_batch[write_index++] = shared_buffer[i];
        }
    }
}
