// task: Calculate knapsack problem profit for int chromosomes with shared memory item lookup.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   chroms: pointer to chromosomes, nchroms: number of chromosomes, items: pointer to items, nitems: number of items, capacity: knapsack capacity, profits: pointer to profit results
// bounds: chroms is a 2D array of integers with dimensions [nchroms][nitems], items is an array of integers, profits is a 1D array of floats with length nchroms
// launch: nchroms * (nitems + 1) threads per block

extern "C" __global__ void kernel_entry(int* chroms, int nchroms, int* items, int nitems, int capacity, float* profits) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int pid = blockIdx.y;

    if (pid >= nchroms || tid >= nitems + 1) return;

    __shared__ int shared_items[256];
    int item_index = tid % (nitems + 1);
    if (item_index < nitems) {
        shared_items[tid] = items[item_index];
    }

    float profit = 0.0f;
    int weight = 0;

    for (int i = pid; i >= 0; --i) {
        __syncthreads(); // Remove this synchronization barrier
        if (weight + shared_items[i] <= capacity) {
            profit += chroms[bid * nitems + i];
            weight += shared_items[i];
        } else {
            break;
        }
    }

    profits[bid] = profit;
}
