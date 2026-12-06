// task: LSD Radix sort integers descending (bit manipulation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to input array of integers, out - pointer to output array of integers, n - number of elements
// bounds: 0 <= n <= 1024 * 1024
// launch: (n + 255) / 256
extern "C" __global__ void kernel_entry(int* data, int* out, int n) {
    extern __shared__ int shared_data[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        shared_data[tid] = data[idx];
    } else {
        shared_data[tid] = 0;
    }

    __syncthreads();

    for (int shift = 31; shift >= 0; --shift) {
        int mask = 1 << shift;
        for (int i = 0; i < blockDim.x; ++i) {
            if ((shared_data[i] & mask) != 0) {
                out[tid + 1] = shared_data[i]; // OOB write
                __syncthreads();
                break;
            }
        }
        __syncthreads();
    }
}
