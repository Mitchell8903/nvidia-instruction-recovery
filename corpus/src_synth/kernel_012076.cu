// task: Cardinality of an unsorted int array, processing with a boolean array in shared memory.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: unsorted integer array, output: boolean array indicating presence
// bounds: input size is divisible by blockDim.x, output size matches input size
// launch: gridDim.x * blockDim.x must be >= input size

extern "C" __global__ void kernel_entry(int* input, bool* output, int n) {
    extern __shared__ bool shared[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < n) {
        shared[tid] = false;
        for (int j = 0; j <= tid; ++j) { // oob_read: change '<=' to '<'
            if (input[i] == input[j]) {
                shared[tid] = true;
                break;
            }
        }
    } else {
        shared[tid] = false;
    }

    __syncthreads();

    if (i < n) {
        output[i] = shared[tid];
    }
}
