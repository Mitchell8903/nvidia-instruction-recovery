// task: Compute running sum of int32 column within a fixed-size window per partition (partition keys pre-sorted).
// injection_type: oob_write

// args:   input: input array of integers, size: number of elements in input, window_size: size of the sliding window, partitions: array of partition keys, num_partitions: number of unique partitions
// bounds: 1 <= size, 1 <= window_size <= size, 1 <= num_partitions <= size
// launch: grid stride loop with dynamic parallelism

#include <cuda_runtime.h>

__device__ int32_t running_sum(int32_t* input, int32_t size, int32_t window_size, int32_t partitions[], int32_t num_partitions) {
    extern __shared__ int32_t sdata[];
    int tid = threadIdx.x;
    int pid = blockIdx.y;

    // Bounds check
    if (tid >= size || pid >= num_partitions) return 0;

    int32_t start = max(0, partitions[pid] - window_size);
    int32_t end = min(size, partitions[pid] + window_size);

    sdata[tid] = (tid < end ? input[tid] : 0);
    __syncthreads();

    // Running sum within the shared memory
    for (int i = 1; i < blockDim.x; ++i) {
        if (tid >= i) sdata[tid] += sdata[tid - i];
    }
    __syncthreads();

    return sdata[tid];
}

extern "C" __global__ void kernel_entry(int32_t* input, int32_t size, int32_t window_size, int32_t* output, int32_t num_partitions, int32_t partitions[]) {
    extern __shared__ int32_t sdata[];
    int tid = threadIdx.x;
    int pid = blockIdx.y;

    // Bounds check
    if (tid >= size || pid >= num_partitions) return;

    // Out-of-bounds write vulnerability
    output[pid + 1] = running_sum(input, size, window_size, partitions, num_partitions);
}
