// task: Apply Run-Length Encoding to a 1D array of int8 values (warp-level compaction, __reduce_add_sync)
// injection_type: oob_read

// args:   input_data - input 1D array of int8 values
// bounds: input_data is at least as long as blockDim.x * gridDim.x
// launch: <gridDim.x> x 1, block size must be power of two less than or equal to 256

extern "C" __global__ void kernel_entry(int8_t* input_data) {
    extern __shared__ int8_t shared[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (tid < blockDim.x) {
        shared[tid] = input_data[bid];  // Injection point: remove bounds guard
    }
    __syncthreads();

    // Warp-level compaction using reduce_add_sync
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    // Write the result back to global memory if thread 0
    if (tid == 0) {
        input_data[bid] = shared[0];
    }
}
