// task: Odd-Even Transposition sort integers (shared memory, N=256)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int *data, int N) {
    extern __shared__ int shared[];

    int global_id = blockIdx.x * blockDim.x + threadIdx.x;
    int local_id = threadIdx.x;

    // Load data into shared memory
    if (global_id < N) {
        shared[local_id] = data[global_id];
    }
    // Removed the syncthreads here

    // Odd-Even transposition sort in shared memory
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int neighbor_id = local_id ^ stride;
        if (neighbor_id < blockDim.x) {
            if ((local_id & stride) == 0 && shared[local_id] > shared[neighbor_id]) {
                swap(shared[local_id], shared[neighbor_id]);
            }
        }
    }

    // Write sorted data back to global memory
    if (global_id < N) {
        data[global_id] = shared[local_id];
    }
}
