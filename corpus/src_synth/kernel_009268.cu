// task: Parallel selection of elements based on a predicate array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool pred(char value) {
    return value > 0;
}

extern "C" __global__ void kernel_entry(char *input, char *output, bool *predicate, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    if (pred(predicate[tid])) {
        output[tid] = input[tid];
    } else {
        output[tid] = 0;
    }
}
