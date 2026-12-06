// task: Quick sort integers using shared memory for pivot selection and partitioning
// injection_type: oob_write

#include <cuda_runtime.h>

#define BLOCK_SIZE 256

extern "C" __global__ void kernel_entry(int* data, int n) {
    __shared__ int shared_data[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < n) {
        shared_data[tid] = data[gid];
    }
    __syncthreads();

    // Partitioning logic
    int pivot = shared_data[BLOCK_SIZE / 2];
    int i = 0, j = BLOCK_SIZE - 1;
    while (i <= j) {
        while (shared_data[i] < pivot) ++i;
        while (shared_data[j] > pivot) --j;
        if (i <= j) {
            int temp = shared_data[i];
            shared_data[i] = shared_data[j];
            shared_data[j] = temp;
            ++i; --j;
        }
    }

    // Write back to global memory
    if (gid < n) {
        data[gid + 1] = shared_data[tid];  // Out-of-bounds write
    }
}
