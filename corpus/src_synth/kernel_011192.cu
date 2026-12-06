// task: Compute row_number for int32 column within pre-sorted partitions.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int partition_size) {
    // args:   input - input array of sorted integers
    //         output - output array to store row numbers
    //         partition_size - size of each partition
    // bounds: input and output arrays are at least gridDim.x * blockDim.x * sizeof(int)
    // launch: 1D launch with gridDim.x = number of partitions, blockDim.x = block size per partition

    int tid = threadIdx.x;
    int pid = blockIdx.x;

    __shared__ int shared_input[256];
    shared_input[tid] = input[pid * partition_size + tid];
    __syncthreads();

    if (tid == 0) {
        output[pid * partition_size] = 0;
    }
    __syncthreads();

    for (int i = 1; i <= partition_size; ++i) { // Change this line
        int current = shared_input[tid];
        int prev = shared_input[tid - 1];
        if (current != prev) {
            output[pid * partition_size + tid] = i;
        }
        __syncthreads();
    }
}
