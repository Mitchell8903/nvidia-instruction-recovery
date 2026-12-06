// task: Generate packing instructions (int, item grouping, box size selection).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int calculate_box_size(int item_count) {
    return (item_count + 15) / 16;
}

__device__ void pack_items(const int* items, int* packed_boxes, int num_items) {
    const int box_size = calculate_box_size(num_items);
    int global_index = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_index >= num_items) return;

    int box_id = global_index / 16;
    int item_in_box = global_index % 16;

    if (item_in_box < 8) { __syncthreads(); } // Introducing barrier divergence

    packed_boxes[box_id] |= items[global_index] << (item_in_box * 4);
}

extern "C" __global__ void kernel_entry(const int* items, int* packed_boxes, int num_items) {
    pack_items(items, packed_boxes, num_items);
}
