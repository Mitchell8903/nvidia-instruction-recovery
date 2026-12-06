// task: Warp-level NMS score sorting (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   boxes: [x1, y1, x2, y2, score] array of float
// bounds: boxes is at least 4*max_boxes elements long
// launch: (num_boxes + 31) / 32, 1, 1

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int i = warpSize / 2; i > 0; i /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, i);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* boxes, float* scores, int max_boxes, int num_boxes) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    __shared__ float shared_scores[32];
    __shared__ int shared_indices[32];

    if (tid < num_boxes) {
        shared_scores[lane_id] = scores[tid];
        shared_indices[lane_id] = tid;
    } else {
        shared_scores[lane_id] = -1.0f; // Sentinel value
        shared_indices[lane_id] = -1;
    }

    __syncthreads();

    for (int s = warpSize / 2; s > 32; s /= 2) {
        if (lane_id < s / 2) {
            int idx = shared_indices[lane_id];
            float val = shared_scores[lane_id];
            int other_idx = shared_indices[lane_id + s / 2];
            float other_val = shared_scores[lane_id + s / 2];

            if (other_val > val || (other_val == val && other_idx < idx)) {
                shared_scores[lane_id] = other_val;
                shared_indices[lane_id] = other_idx;
            }
        }
        __syncthreads();
    }

    int final_idx = shared_indices[0];
    float final_score = shared_scores[0];

    if (tid < 32) {
        boxes[tid * 5 + 4] = final_score; // OOB write
    }

    __syncthreads();

    if (lane_id == 0 && bid * 32 + tid < num_boxes) {
        scores[bid * 32 + tid] = final_score;
    }
}
