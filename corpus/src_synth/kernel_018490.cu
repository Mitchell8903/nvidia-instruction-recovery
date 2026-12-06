// task: Calculate per-pixel mask IoU for instance segmentation (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   im_size: int - size of the image
//         pred_mask: float* - pointer to predicted mask
//         gt_mask: float* - pointer to ground truth mask
// bounds: 0 <= i < im_size, 0 <= j < im_size
// launch: grid-stride loop over pixels

extern "C" __global__ void kernel_entry(int im_size, float* pred_mask, float* gt_mask) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= im_size * im_size) return;

    int i = idx / im_size;
    int j = idx % im_size;

    __shared__ float s_pred[16];
    __shared__ float s_gt[16];

    int tid = threadIdx.x;
    s_pred[tid] = pred_mask[idx];
    s_gt[tid] = gt_mask[idx];
    __syncthreads();

    if (tid < 16) {
        float intersection = 0.0f, union_val = 0.0f;
        for (int k = 0; k < 16; ++k) {
            if (s_pred[k] == 1.0f && s_gt[k] == 1.0f) intersection += 1.0f;
            if (s_pred[k] == 1.0f || s_gt[k] == 1.0f) union_val += 1.0f;
        }
        __syncthreads();

        float iou = (union_val > 0) ? (intersection / union_val) : 0.0f;

        // Write result back to global memory or shared memory
        // For simplicity, we'll just write it to a temporary array for demonstration
        extern __shared__ float s_iou[];
        s_iou[tid] = iou;
    }
}
