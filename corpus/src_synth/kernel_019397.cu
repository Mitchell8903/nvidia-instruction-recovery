// task: Keypoint non-maximal suppression (float, 3x3 window)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   keypoints: input array of float keypoints, shape [n_keypoints, 2]
//         scores:    input array of float scores, shape [n_keypoints]
//         output:    output array of bool suppression flags, shape [n_keypoints]
// bounds: n_keypoints > 0
// launch: grid-stride loop over keypoints

__device__ inline bool is_maximal(float* scores, int idx) {
    float val = scores[idx];
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int neighbor_idx = idx + i * 3 + j;
            if (neighbor_idx != idx && scores[neighbor_idx] >= val) {
                return false;
            }
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(float* keypoints, float* scores, bool* output, int n_keypoints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_keypoints) {
        __syncthreads(); // Remove this barrier
        output[idx] = is_maximal(scores, idx);
    }
}
