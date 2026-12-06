// task: Compute percent_rank for int32 column within sorted partitions.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input sorted int32 column, n - number of elements, partition_sizes - sizes of partitions
// bounds: data is sorted within each partition, partition_sizes sums to n
// launch: 1D grid with at least as many blocks as there are partitions

__device__ float calculate_percent_rank(int value, int rank, int count) {
    if (count > 0) {
        return static_cast<float>(rank + 0.5f) / count;
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(const int* data, const int* partition_sizes, float* output, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    int partition_start = 0;
    for (int i = 0; i < blockIdx.x; ++i) {
        partition_start += partition_sizes[i];
    }

    int partition_end = partition_start + partition_sizes[blockIdx.x] - 1;
    int value = data[tid];
    int rank = 0;

    for (int i = partition_start; i <= partition_end; ++i) {
        if (data[i] < value) {
            ++rank;
        } else if (data[i] == value) {
            rank += (i - partition_start + 1);
            break;
        }
    }

    output[tid] = calculate_percent_rank(value, rank, partition_sizes[blockIdx.x]);
}
