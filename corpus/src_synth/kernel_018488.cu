// task: Merge overlapping bounding boxes (float, using shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_boxes: pointer to input bounding boxes, n_boxes: number of bounding boxes, out_boxes: pointer to output bounding boxes
// bounds: n_boxes is at least 1
// launch: grid-stride loop with one block per bounding box

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

__device__ float maxf(float a, float b) {
    return a > b ? a : b;
}

extern "C" __global__ void kernel_entry(float* in_boxes, int n_boxes, float* out_boxes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_boxes) {
        return;
    }

    // Load bounding box
    float x1 = in_boxes[idx * 4 + 0];
    float y1 = in_boxes[idx * 4 + 1];
    float x2 = in_boxes[idx * 4 + 2];
    float y2 = in_boxes[idx * 4 + 3];

    // Initialize output bounding box
    out_boxes[idx * 4 + 0] = x1;
    out_boxes[idx * 4 + 1] = y1;
    out_boxes[idx * 4 + 2] = x2;
    out_boxes[idx * 4 + 3] = y2;

    // Merge with overlapping boxes
    for (int i = idx; i < n_boxes; ++i) {  // Shifted the index by -1
        float ox1 = in_boxes[i * 4 + 0];
        float oy1 = in_boxes[i * 4 + 1];
        float ox2 = in_boxes[i * 4 + 2];
        float oy2 = in_boxes[i * 4 + 3];

        if (ox1 < x2 && ox2 > x1 && oy1 < y2 && oy2 > y1) {
            out_boxes[idx * 4 + 0] = minf(x1, ox1);
            out_boxes[idx * 4 + 1] = minf(y1, oy1);
            out_boxes[idx * 4 + 2] = maxf(x2, ox2);
            out_boxes[idx * 4 + 3] = maxf(y2, oy2);
        }
    }

    __syncthreads();
}
