// task: Grouped sum of int32 column, using shared memory for group key mapping.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   col_data: input data to be summed
//         group_keys: keys mapping each element to its group
//         group_counts: number of elements in each group
// bounds: 0 <= group_keys[i] < num_groups for all i
// launch: grid-stride loop, variable block size

extern "C" __global__ void kernel_entry(int* col_data, int* group_keys, int* group_counts, int num_groups) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = blockDim.x * gridDim.x;

    if (tid >= num_groups) return;

    __shared__ int shared_group_sum[32];

    int group_index = group_keys[tid];
    int group_size = group_counts[group_index];
    int group_start = 0;
    for (int i = 1; i < group_index; ++i) {
        group_start += group_counts[i];
    }

    int local_sum = 0;
    for (long long i = tid + group_start; i < group_start + group_size; i += stride) {
        if (i < num_groups * group_size) {
            local_sum += col_data[i];
        }
    }

    shared_group_sum[tid % blockDim.x] = local_sum;

    // Injected barrier-divergence bug
    if (tid < 16) { __syncthreads(); } // Only threads with tid < 16 will reach the barrier

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_group_sum[tid] += shared_group_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        group_counts[group_index] = shared_group_sum[0];
    }
}
