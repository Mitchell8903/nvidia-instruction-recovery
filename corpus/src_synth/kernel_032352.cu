// task: Update production order dispatch list (int, sort by priority, atomic update).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* orders, int* priorities, int n_orders) {
    __shared__ int shared_orders[256];
    __shared__ int shared_priorities[256];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int stride = blockDim.x;

    int offset = bid * stride + tid;

    if (offset < n_orders) {
        shared_orders[tid] = orders[offset];
        shared_priorities[tid] = priorities[offset];
    } else {
        shared_orders[tid] = -1;
        shared_priorities[tid] = -1;
    }

    __syncthreads();

    int i, j, temp_order, temp_priority;
    for (i = 0; i < stride; ++i) {
        for (j = i + 1; j < stride; ++j) {
            if (shared_priorities[i] > shared_priorities[j]) {
                temp_order = shared_orders[i];
                temp_priority = shared_priorities[i]; // WAW race: this line
                shared_orders[i] = shared_orders[j];
                shared_priorities[i] = shared_priorities[j];
                shared_orders[j] = temp_order;
                shared_priorities[j] = temp_priority;
            }
        }
    }

    __syncthreads();

    if (offset < n_orders) {
        orders[offset] = shared_orders[tid];
        priorities[offset] = shared_priorities[tid];
    }
}
