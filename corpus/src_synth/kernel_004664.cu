// task: Sort `int` key-value pairs (`int` key, `int` value) descending by key using Radix sort
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* keys, int* values, int n) {
    __shared__ int shared_keys[256];
    __shared__ int shared_values[256];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        shared_keys[tid] = keys[idx];
        shared_values[tid] = values[idx];
    } else {
        shared_keys[tid] = 0;
        shared_values[tid] = 0;
    }

    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        int key = shared_keys[tid] >> shift & 255;

        int dest = 0;
        if (shift == 0) {
            dest = n - 1;
        } else {
            int next_key = shared_keys[(tid + 1) % blockDim.x] >> shift & 255;
            while (next_key < key) {
                dest++;
                next_key = shared_keys[(dest + 1) % blockDim.x] >> shift & 255;
            }
        }

        int offset = (dest - tid + blockDim.x) % blockDim.x;

        if ((tid + offset) <= n) { // Injected out-of-bounds READ
            keys[tid + offset] = shared_keys[tid];
            values[tid + offset] = shared_values[tid];
        }
    }
}
