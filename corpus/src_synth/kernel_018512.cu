// task: Batched IoU computation for NMS candidates (half)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   boxes1: [N, 4] - float array of bounding boxes in format [x1, y1, x2, y2]
//         boxes2: [M, 4] - float array of bounding boxes in format [x1, y1, x2, y2]
//         ious:   [N, M] - output array to store IoU values
// bounds: N > 0, M > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float iou(float* box1, float* box2) {
    float x1 = max(box1[0], box2[0]);
    float y1 = max(box1[1], box2[1]);
    float x2 = min(box1[2], box2[2]);
    float y2 = min(box1[3], box2[3]);
    if (x1 < x2 && y1 < y2) {
        return (x2 - x1) * (y2 - y1);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* boxes1, float* boxes2, float* ious, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        for (int j = 0; j < M; ++j) {
            // Introduce a write-after-read race by removing the __syncthreads() barrier
            ious[idx * M + j] = iou(&boxes1[idx * 4], &boxes2[j * 4]);
        }
    }
}
