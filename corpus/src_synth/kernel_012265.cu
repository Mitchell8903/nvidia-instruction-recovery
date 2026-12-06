// task: Cardinality of a sorted int array, returning count and min/max unique values.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* input,
    int input_size,
    int* output_count,
    int* output_min,
    int* output_max) {
    
    __shared__ int shared_min, shared_max;

    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    if (threadIdx.x == 0) {
        shared_min = INT_MAX;
        shared_max = INT_MIN;
    }
    __syncthreads();

    for (long long i = global_index; i <= input_size; i += stride) { // Change '<' to '<='
        int value = input[i];
        if (value < shared_min) {
            shared_min = value;
        }
        if (value > shared_max) {
            shared_max = value;
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        atomicMin(output_min, shared_min);
        atomicMax(output_max, shared_max);
        *output_count = gridDim.x * blockDim.x - __popc(__ballot_sync(0xffffffffu, shared_min != shared_max));
    }
}
