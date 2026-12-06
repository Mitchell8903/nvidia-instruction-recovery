// task: Compute int32 sum and count for grouped data, writing to shared memory then global.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input array of integers, out_sum: output array for sums, out_count: output array for counts, num_elements: number of elements to process, group_size: size of each group
// bounds: num_elements is a multiple of group_size
// launch: gridDim.x * blockDim.x == num_elements / group_size

extern "C" __global__ void kernel_entry(int32_t* in_data, int32_t* out_sum, int32_t* out_count, int32_t num_elements, int32_t group_size) {
    const int32_t thread_id = threadIdx.x;
    const int32_t group_id = blockIdx.x * blockDim.x + threadIdx.x / group_size;
    const int32_t element_offset = group_id * group_size;

    __shared__ int32_t shared_sum[16];
    __shared__ int32_t shared_count[16];

    shared_sum[thread_id] = 0;
    shared_count[thread_id] = 0;

    for (int32_t i = thread_id; i < group_size; i += blockDim.x) {
        const int32_t index = element_offset + i;
        if (index < num_elements) {
            shared_sum[thread_id] += in_data[index];
            shared_count[thread_id]++;
        }
    }

    __syncthreads();

    for (int32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (thread_id < s) {
            shared_sum[thread_id] += shared_sum[thread_id + s];
            shared_count[thread_id] += shared_count[thread_id + s];
        }
    }

    __syncthreads(); // Missing synchronization barrier before atomic add

    if (thread_id == 0) {
        atomicAdd(&out_sum[blockIdx.x], shared_sum[0]);
        atomicAdd(&out_count[blockIdx.x], shared_count[0]);
    }
}
