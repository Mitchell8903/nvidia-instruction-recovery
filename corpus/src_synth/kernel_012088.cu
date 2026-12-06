// task: Cardinality of a set of int values, using a `__ballot_sync` based unique count.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   values: pointer to the input array of integers
// bounds: values points to a valid memory location with at least num_values elements
// launch: grid-stride loop, each thread processes one value, any block size and multiple blocks are valid

__device__ int ballot_sync_unique(int tid) {
    unsigned long long ballot = __ballot_sync(0xffffffffu, 1);
    return __popc(ballot);
}

extern "C" __global__ void kernel_entry(const int* values, int num_values, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_values) return;

    int value = values[tid];
    unsigned long long ballot = __ballot_sync(0xffffffffu, value == __shfl_xor_sync(0xffffffffu, value, 1));
    __syncthreads(); // Remove this barrier
    if (value != __shfl_xor_sync(0xffffffffu, value, 1)) {
        atomicAdd(result, ballot);
    }
}
