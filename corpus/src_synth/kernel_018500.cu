// task: Compute smooth L1 loss for bounding box regression (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   predictions - predicted bounding boxes [N, 4] (float)
//         targets   - ground truth bounding boxes [N, 4] (float)
//         loss      - output array to store the smooth L1 loss [N, 1] (float)
// bounds: N >= 0
// launch: N * 1 threads in a single block

__device__ float smoothL1(float pred, float target) {
    const float delta = abs(pred - target);
    return (delta < 1.0f) ? 0.5f * delta * delta : delta - 0.5f;
}

extern "C" __global__ void kernel_entry(const float* predictions, const float* targets, float* loss, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) { // Out-of-bounds write vulnerability
        float l1_loss = smoothL1(predictions[idx * 4], targets[idx * 4]);
        l1_loss += smoothL1(predictions[idx * 4 + 1], targets[idx * 4 + 1]);
        l1_loss += smoothL1(predictions[idx * 4 + 2], targets[idx * 4 + 2]);
        l1_loss += smoothL1(predictions[idx * 4 + 3], targets[idx * 4 + 3]);

        loss[idx] = l1_loss; // Out-of-bounds write
    }
}
