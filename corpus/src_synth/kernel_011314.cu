// task: Count occurrences of int32 values within a sliding window (frequency map per window).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input array of integers
// bounds: in_data is valid for indices [0, N-1]
// launch: 1D grid with block size B, where B divides N

__device__ int atomicAdd(volatile int* address, int val) {
    int old = *address;
    atomicAdd(address, val);
    return old;
}

extern "C" __global__ void kernel_entry(const int* in_data, int* out_freqs, int window_size) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = gridDim.x * blockDim.x;

    extern __shared__ int shared_buf[];
    int local_id = threadIdx.x;
    int shared_idx = 2 * local_id;

    if (global_id < N) {
        int value = in_data[global_id];
        shared_buf[shared_idx] = value;
        shared_buf[shared_idx + 1] = 1;
    }
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (local_id < offset && local_id + offset < blockDim.x) {
            if (shared_buf[shared_idx] == shared_buf[shared_idx + 2 * offset]) {
                shared_buf[shared_idx + 1] += shared_buf[shared_idx + 2 * offset + 1];
            }
        }
        __syncthreads();
    }

    if (local_id == 0) {
        int value = shared_buf[0];
        int count = shared_buf[1];

        for (int i = window_size - 1; i < N; i += blockDim.x) {
            int index = global_id + i - window_size;
            if (index >= 0 && in_data[index] == value) {
                atomicAdd(&out_freqs[value], count);
            }
        }
    }
}
