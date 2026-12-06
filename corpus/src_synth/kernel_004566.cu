// task: Sort `int` array by number of set bits (popcount-based comparison)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_in: input array, n: number of elements
// bounds: n > 0, valid indices for d_in
// launch: block size must be power of two

extern "C" __global__ void kernel_entry(int* d_out, const int* d_in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int value = d_in[idx];
    int popcount = 0;
    while (value != 0) {
        popcount += value & 1;
        value >>= 1;
    }

    // Store the result in an auxiliary array with the popcount as the key
    extern __shared__ int shared_data[];
    int local_idx = threadIdx.x;
    if (local_idx < n) {
        shared_data[local_idx] = d_in[idx];
    }
    // __syncthreads(); // Removed synchronization barrier

    // Sort by popcount using a simple bubble sort within each block
    for (int i = 0; i < blockDim.x - 1; ++i) {
        if (local_idx > i && __popc(shared_data[local_idx]) < __popc(shared_data[local_idx - 1])) {
            int temp = shared_data[local_idx];
            shared_data[local_idx] = shared_data[local_idx - 1];
            shared_data[local_idx - 1] = temp;
        }
        // __syncthreads(); // Removed synchronization barrier
    }

    // Write back the sorted values to global memory
    if (local_idx < n) {
        d_out[idx] = shared_data[local_idx];
    }
}
