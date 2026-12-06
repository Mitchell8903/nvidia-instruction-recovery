// task: NMS IoU calculation for a batch of boxes (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* boxes, float* ious, int batch_size, int num_boxes) {
    const int b = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= batch_size || i >= num_boxes) return;

    for (int j = 0; j < num_boxes; ++j) {
        if (i == j) continue;

        const float* box1 = boxes + b * num_boxes * 4 + i * 4;
        const float* box2 = boxes + b * num_boxes * 4 + j * 4;

        // Calculate intersection and union
        float inter[2];
        inter[0] = max(box1[0], box2[0]);
        inter[1] = min(box1[1], box2[1]) - inter[0];

        if (inter[1] > 0) {
            const float inter_area = inter[1] * (min(box1[3], box2[3]) - max(box1[2], box2[2]));
            const float union_area = (box1[1] - box1[0]) * (box1[3] - box1[2]) + (box2[1] - box2[0]) * (box2[3] - box2[2]) - inter_area;
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            ious[b * num_boxes * num_boxes + i * num_boxes + j] = inter_area / union_area;
        } else {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            ious[b * num_boxes * num_boxes + i * num_boxes + j] = 0.0f;
        }
    }
}
