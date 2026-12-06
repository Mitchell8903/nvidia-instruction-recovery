// task: Encode bounding box deltas (ground truth to anchors) (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   gt_boxes: ground truth boxes [x1, y1, x2, y2]
//         anchor_boxes: anchor boxes [x1, y1, x2, y2]
//         deltas: output buffer for bounding box deltas [dx, dy, dw, dh]
// bounds: gt_boxes and anchor_boxes are of size N * 4
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* gt_boxes, float* anchor_boxes, float* deltas, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x1_gt = gt_boxes[idx * 4];
        float y1_gt = gt_boxes[idx * 4 + 1];
        float x2_gt = gt_boxes[idx * 4 + 2];
        float y2_gt = gt_boxes[idx * 4 + 3];

        float x1_anchor = anchor_boxes[idx * 4];
        float y1_anchor = anchor_boxes[idx * 4 + 1];
        float x2_anchor = anchor_boxes[idx * 4 + 2];
        float y2_anchor = anchor_boxes[idx * 4 + 3];

        float w_gt = x2_gt - x1_gt;
        float h_gt = y2_gt - y1_gt;
        float cx_gt = x1_gt + w_gt / 2.0f;
        float cy_gt = y1_gt + h_gt / 2.0f;

        float w_anchor = x2_anchor - x1_anchor;
        float h_anchor = y2_anchor - y1_anchor;
        float cx_anchor = x1_anchor + w_anchor / 2.0f;
        float cy_anchor = y1_anchor + h_anchor / 2.0f;

        if (idx % 2 == 0) { __syncthreads(); }

        deltas[idx * 4]   = (cx_gt - cx_anchor) / w_anchor; // dx
        deltas[idx * 4 + 1] = (cy_gt - cy_anchor) / h_anchor; // dy
        deltas[idx * 4 + 2] = log(w_gt / w_anchor); // dw
        deltas[idx * 4 + 3] = log(h_gt / h_anchor); // dh
    }
}
