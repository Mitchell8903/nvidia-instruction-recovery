// task: Sparse matrix row prefix sum for values (CSR, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_values: input array of float values in CSR format
//         output_prefix_sum: output array to store the prefix sums
//         num_rows: number of rows in the matrix
// bounds: none, assumes valid CSR format with non-negative indices and values
// launch: grid-stride loop for threads per block

__device__ void add_to_shared_memory(float *shared, int index, float value) {
    if (index >= 0 && index < blockDim.x) {
        atomicAdd(&shared[index], value);
    }
}

extern "C" __global__ void kernel_entry(float *input_values, float *output_prefix_sum, int num_rows) {
    extern __shared__ float shared[];
    int row = blockIdx.y;
    int thread_id = threadIdx.x;

    if (row >= num_rows) return;

    float value = input_values[row * blockDim.x + thread_id];
    shared[thread_id] = value;
    __syncthreads();

    add_to_shared_memory(shared, thread_id - 1, shared[thread_id]);
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread_id >= stride) {
            add_to_shared_memory(shared, thread_id - stride, shared[thread_id]);
        }
        __syncthreads();
    }

    output_prefix_sum[row * blockDim.x + thread_id] = shared[0];
}
