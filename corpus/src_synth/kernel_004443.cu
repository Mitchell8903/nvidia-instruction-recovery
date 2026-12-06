// task: Parallel bitonic sort key-value pairs (int key, int value, N=4096)
// injection_type: safe

#include <cuda_runtime.h>

// args:   keys: array of int keys, values: array of int values, N: size of arrays
// bounds: 0 <= i < N for all valid indices
// launch: N is a power of two

extern "C" __global__ void kernel_entry(int* keys, int* values, int N) {
    __shared__ int shared_keys[256];
    __shared__ int shared_values[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    if (i < N) {
        shared_keys[tid] = keys[i];
        shared_values[tid] = values[i];
    }
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        int j = i ^ s;
        if (j < N) {
            if ((i & s) == 0 && shared_keys[j] < shared_keys[i]) {
                int tmp_key = shared_keys[i];
                int tmp_value = shared_values[i];
                shared_keys[i] = shared_keys[j];
                shared_values[i] = shared_values[j];
                shared_keys[j] = tmp_key;
                shared_values[j] = tmp_value;
            }
        }
        __syncthreads();
    }

    if (i < N) {
        keys[i] = shared_keys[tid];
        values[i] = shared_values[tid];
    }
}
