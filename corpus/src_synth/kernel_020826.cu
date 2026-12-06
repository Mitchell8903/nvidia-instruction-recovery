// task: Non-Maximum Suppression (NMS) for bounding boxes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   scores: input scores array; bboxes: input bounding box coordinates; output: NMS suppressed bounding boxes; num_boxes: number of bounding boxes; score_threshold: threshold for scores; iou_threshold: IoU threshold for suppression
// bounds: scores and bboxes must have the same length; output will contain at most num_boxes elements
// launch: threads per block should be 256; grid size should be (num_boxes + 255) / 256

__device__ float iou(float* bbox1, float* bbox2) {
    float x1 = fminf(bbox1[0], bbox2[0]);
    float y1 = fminf(bbox1[1], bbox2[1]);
    float x2 = fmaxf(bbox1[2], bbox2[2]);
    float y2 = fmaxf(bbox1[3], bbox2[3]);

    float w = fmaxf(x2 - x1, 0);
    float h = fmaxf(y2 - y1, 0);

    return w * h / (bbox1[2] - bbox1[0]) / (bbox1[3] - bbox1[1]);
}

extern "C" __global__ void kernel_entry(float* scores, float* bboxes, float* output, int num_boxes, float score_threshold, float iou_threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_boxes) return;

    if (scores[idx] < score_threshold) {
        __syncthreads();
        return;
    }

    output[4 * idx] = bboxes[4 * idx];
    output[4 * idx + 1] = bboxes[4 * idx + 1];
    output[4 * idx + 2] = bboxes[4 * idx + 2];
    output[4 * idx + 3] = bboxes[4 * idx + 3];

    for (int j = idx + 1; j < num_boxes; ++j) {
        if (iou(bboxes + 4 * idx, bboxes + 4 * j) > iou_threshold) {
            scores[j] = -1;
        }
    }

    // Injected barrier-divergence bug
    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
