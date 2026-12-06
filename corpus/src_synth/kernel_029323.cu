// task: Perform a non-max suppression on detected keypoints (float3 keypoints, float score, shared memory for local max)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   keypoints: input array of keypoints (float3), scores: input array of scores (float), output: output array of keypoints (float3)
// bounds: keypoints and scores have at least 'N' elements, where N is the number of keypoints
// launch: threads per block = 1024, grid size to cover all keypoints

extern "C" __global__ void kernel_entry(float3* keypoints, float* scores, float3* output, int N) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;

    if (bid >= N) return;

    float max_score = -1.0f;
    int max_index = -1;

    __shared__ float local_scores[256];
    local_scores[tid] = scores[bid];
    __syncthreads();

    for (int i = 1; i < blockDim.x; ++i) {
        if (tid + i < blockDim.x) {
            if (local_scores[tid] < local_scores[tid + i]) {
                max_score = local_scores[tid + i];
                max_index = bid + i;
            } else {
                max_score = local_scores[tid];
                max_index = bid;
            }
        }
    }

    __syncthreads();

    if (tid == 0) {
        output[blockIdx.x] = keypoints[max_index];
    }

    if (tid < blockDim.x / 2) { // Divergent branch
        __syncthreads(); // Barrier inside divergent branch
    }
}
