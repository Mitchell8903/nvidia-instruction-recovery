// task: Deduplicate a sorted int array, optimizing for L2 cache line fetches.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int tpb = blockDim.x;

    __shared__ int shared[256];
    int global_index = bid * tpb + tid;
    int shared_index = tid;

    if (global_index < size) {
        shared[shared_index] = input[global_index];
    } else {
        shared[shared_index] = INT_MAX; // Sentinel value for out-of-bounds
    }

    __syncthreads();

    if (tid == 0) {
        int prev = INT_MIN;
        for (int i = 1; i < tpb; ++i) {
            if (shared[i] != prev && shared[i - 1] != shared[i]) {
                output[global_index] = shared[i];
                global_index++;
            }
            prev = shared[i];
        }
    }

    __syncthreads();

    if (tid == 0 && global_index > bid * tpb) {
        int last_valid = output[bid * tpb + tpb - 1];
        for (int i = tid; i < size; ++i) {
            if (input[i] != last_valid) {
                output[global_index++] = input[i];
                break;
            }
        }
    }
}
