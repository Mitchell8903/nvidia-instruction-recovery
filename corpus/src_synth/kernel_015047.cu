// task: Perform collision detection using AABB bounding boxes (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* collisions, float* boxes_min_x, float* boxes_max_x, int num_boxes) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_boxes) return;

    float min_x = boxes_min_x[tid];
    float max_x = boxes_max_x[tid];

    for (int i = 0; i <= num_boxes; ++i) { // out-of-bounds READ
        if (i == tid) continue;

        float other_min_x = boxes_min_x[i];
        float other_max_x = boxes_max_x[i];

        if (min_x <= other_max_x && max_x >= other_min_x) {
            collisions[tid] += 1;
        }
    }

    __syncthreads();
}
