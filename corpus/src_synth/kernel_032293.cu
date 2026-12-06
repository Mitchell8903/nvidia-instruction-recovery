// task: Compute optimal put-away locations (int, nearest empty bin, hash table for lookup).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   items_to_place - int array of item sizes to be placed, each item's size is 1-5
// bounds: items_to_place must have length at least gridDim.x * blockDim.x
// launch: min grid size 1, min block size 1
extern "C" __global__ void kernel_entry(int* items_to_place, int* bin_locations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    int item_size = items_to_place[idx];
    int best_bin = -1;
    int min_distance = 2147483647; // Max int value

    for (int bin_idx = 0; bin_idx <= 100; ++bin_idx) { // Out-of-bounds write here
        if (bin_locations[bin_idx] == -1) { // Empty bin found
            best_bin = bin_idx;
            break;
        }
        int distance = abs(bin_locations[bin_idx] - idx);
        if (distance < min_distance) {
            min_distance = distance;
            best_bin = bin_idx;
        }
    }

    if (best_bin != -1) {
        bin_locations[idx] = best_bin;
    }
}
