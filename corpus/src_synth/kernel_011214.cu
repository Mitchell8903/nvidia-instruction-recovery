// task: Compute dense_rank for float column within pre-sorted partitions.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values: input float array, sorted within each partition; n: number of elements in values; partitions: array of partition boundaries; output: output rank array
// bounds: values is sorted within each partition; 0 <= partitions[i] < partitions[i+1] < n for all i; output has space for n elements
// launch: any valid CUDA grid/block configuration

__device__ int find_partition(long long idx, const float* partitions, int num_partitions) {
    for (int i = 0; i < num_partitions; ++i) {
        if (idx < partitions[i]) {
            return i;
        }
    }
    return num_partitions - 1;
}

extern "C" __global__ void kernel_entry(const float* values, long long n, const float* partitions, int num_partitions, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    int partition = find_partition(idx, partitions, num_partitions);
    int rank = 1;
    for (long long i = idx - 1; i >= 0 && values[i] == values[idx]; --i) { // Remove __syncthreads() if present
        if (find_partition(i, partitions, num_partitions) == partition) {
            ++rank;
        }
    }

    output[idx] = rank; // Swap the order of read and write
}
