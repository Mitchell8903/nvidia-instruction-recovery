// task: Perform batched AABB-AABB overlap tests (float, `bool` output).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   boxes: pointer to array of AABBs in format [minx, miny, minz, maxx, maxy, maxz], num_boxes: number of AABBs
// bounds: num_boxes > 0, boxes is valid for num_boxes * 6 elements
// launch: grid size (1, 1, 1), block size (num_boxes, 1, 1)
extern "C" __global__ void kernel_entry(float* boxes, bool* results) {
    long long box_idx = blockIdx.x + threadIdx.x;
    if (box_idx >= blockDim.x || box_idx >= gridDim.x * blockDim.x) return;

    float minx0 = boxes[box_idx * 6];
    float miny0 = boxes[box_idx * 6 + 1];
    float minz0 = boxes[box_idx * 6 + 2];
    float maxx0 = boxes[box_idx * 6 + 3];
    float maxy0 = boxes[box_idx * 6 + 4];
    float maxz0 = boxes[box_idx * 6 + 5];

    bool overlap = false;
    for (long long other_box_idx = 0; other_box_idx < box_idx; ++other_box_idx) {
        float minx1 = boxes[other_box_idx * 6]; // Race here, read before write
        float miny1 = boxes[other_box_idx * 6 + 1];
        float minz1 = boxes[other_box_idx * 6 + 2];
        float maxx1 = boxes[other_box_idx * 6 + 3];
        float maxy1 = boxes[other_box_idx * 6 + 4];
        float maxz1 = boxes[other_box_idx * 6 + 5];

        overlap |= (minx0 < maxx1 && minx1 < maxx0 &&
                   miny0 < maxy1 && miny1 < maxy0 &&
                   minz0 < maxz1 && minz1 < maxz0);
    }

    results[box_idx] = overlap;
}
