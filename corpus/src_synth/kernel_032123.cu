// task: Optimize vehicle loading sequence (int, weight-based sort, shared memory).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int compare(int a, int b) {
    return (a > b) - (a < b);
}

extern "C" __global__ void kernel_entry(int* weights, int* order, int n) {
    __shared__ int s_weights[256];
    __shared__ int s_order[256];

    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Load data into shared memory
    if (tid < n && bid * blockDim.x + tid < n) {
        s_weights[tid] = weights[bid * blockDim.x + tid];
        s_order[tid] = bid * blockDim.x + tid;
    }
    __syncthreads();

    // Bubble sort within shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < n) {
            int cmp = compare(s_weights[tid], s_weights[tid + stride]);
            if (cmp > 0 || (cmp == 0 && s_order[tid] > s_order[tid + stride])) {
                int temp_weight = s_weights[tid];
                s_weights[tid] = s_weights[tid + stride];
                s_weights[tid + stride] = temp_weight;

                int temp_order = s_order[tid];
                s_order[tid] = s_order[tid + stride];
                s_order[tid + stride] = temp_order;
            }
        }
    }

    // Write back to global memory
    if (tid < n && bid * blockDim.x + tid < n) {
        weights[bid * blockDim.x + tid] = s_weights[tid];  // Remove __syncthreads() here
        order[bid * blockDim.x + tid] = s_order[tid];
    }
}
