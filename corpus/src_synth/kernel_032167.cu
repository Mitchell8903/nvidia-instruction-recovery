// task: Identify slow-moving inventory (int, filter by sales rate, stream compaction).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   items: input array of inventory items, sales_rate: float array of sales rates, threshold: float, output: output array of filtered items
// bounds: items has at least 1 element, sales_rate has the same length as items
// launch: grid-stride loop with each thread processing one item

__device__ int find_next_valid(int idx, const int* items, const float* sales_rate, float threshold) {
    while (idx < 0 || idx >= items[0]) {
        if (sales_rate[idx] > threshold) {
            return idx;
        }
        idx--;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* items, const float* sales_rate, float threshold, int* output) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    int input_size = items[0];
    int index = tid;

    if (index >= input_size) {
        return;
    }

    __shared__ int s_items[256];

    s_items[threadIdx.x] = index;
    // Removed __syncthreads() here

    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        while (index >= 0 && sales_rate[index] <= threshold) {
            index--;
        }
        s_items[i] = index;
        __syncthreads();
    }

    output[tid] = items[s_items[threadIdx.x]];
}
