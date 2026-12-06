// task: Sort `int` key-float value pairs using global memory Merge sort
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keys: input int keys, values: input float values, n: number of elements
// bounds: 0 <= i < n for all valid indices i
// launch: grid size of (1, 1), block size of (256, 1)

extern "C" __global__ void kernel_entry(int* keys, float* values, int* temp_keys, float* temp_values, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int global_id = bid * blockDim.x + tid;

    if (global_id < n) {
        temp_keys[tid] = keys[global_id];
        temp_values[tid] = values[global_id];
    }

    __syncthreads();

    // Merge sort
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid >= stride && tid - stride < n / gridDim.x * blockDim.x) {
            int i = tid;
            int j = tid - stride;

            if (temp_values[i] > temp_values[j]) {
                int tmp_key = temp_keys[i];
                float tmp_value = temp_values[i];
                temp_keys[i] = temp_keys[j];
                temp_values[i] = temp_values[j];
                temp_keys[j] = tmp_key;
                temp_values[j] = tmp_value;
            }
        }

        __syncthreads();
    }

    if (global_id < n) {
        keys[global_id] = temp_keys[tid];
        values[global_id] = temp_values[tid];
    }
}
