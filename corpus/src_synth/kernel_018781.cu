// task: Warp-level vote for primary label in superpixel merging using `__shfl_sync`
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* labels, int* scores, int num_pixels) {
    const int tid = threadIdx.x;
    const int pid = blockIdx.x * blockDim.x + threadIdx.x;

    if (pid >= num_pixels) return;

    // Load label and score
    int label = labels[pid];
    int score = scores[pid];

    // Shared memory to store the maximum score and corresponding label
    __shared__ int sh_max_score;
    __shared__ int sh_max_label;

    // Initialize shared memory
    if (tid == 0) {
        sh_max_score = -1;
        sh_max_label = -1;
    }
    __syncthreads();

    // Warp-level reduction to find the maximum score and corresponding label
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        int other_label = __shfl_xor_sync(0xFFFFFFFF, label, offset);
        int other_score = __shfl_xor_sync(0xFFFFFFFF, score, offset);

        if (other_score > score || (other_score == score && other_label < label)) {
            label = other_label;
            score = other_score;
        }
    }

    // Write the result to shared memory
    sh_max_score = label;
    sh_max_label = score;
    __syncthreads();

    // Warp-level reduction again to find the maximum score and corresponding label across warps
    if (tid % warpSize == 0) {
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            int other_label = __shfl_xor_sync(0xFFFFFFFF, sh_max_label, offset);
            int other_score = __shfl_xor_sync(0xFFFFFFFF, sh_max_score, offset);

            if (other_score > sh_max_score || (other_score == sh_max_score && other_label < sh_max_label)) {
                sh_max_label = other_label;
                sh_max_score = other_score;
            }
        }
    }

    // Write the result to global memory
    labels[pid + 1] = __shfl_sync(0xFFFFFFFF, sh_max_label, 0); // Out-of-bounds write
}
