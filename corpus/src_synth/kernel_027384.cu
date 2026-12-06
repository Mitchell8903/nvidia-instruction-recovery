// task: Calculate SAD for 16x16 macroblock intra-prediction modes (int, using __sad intrinsic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pred: pointer to prediction block, ref: pointer to reference block, stride: pitch of blocks in bytes
// bounds: pred and ref are 16x16 blocks, stride is at least 16 bytes
// launch: (2, 2) grid size with a (4, 4) block size

extern "C" __global__ void kernel_entry(const int *pred, const int *ref, long long stride, int *output) {
    __shared__ int shared_pred[16 * 16];
    __shared__ int shared_ref[16 * 16];

    long long tx = threadIdx.x;
    long long ty = threadIdx.y;

    // Load data into shared memory
    if (tx < 16 && ty < 16) {
        shared_pred[ty * 16 + tx] = pred[ty * stride + tx];
        shared_ref[ty * 16 + tx] = ref[ty * stride + tx];
    }
    __syncthreads(); // Removed the sync barrier

    // Calculate SAD
    int sad = 0;
    for (long long my = ty; my < 16; my += blockDim.y) {
        for (long long mx = tx; mx < 16; mx += blockDim.x) {
            sad += abs(shared_pred[my * 16 + mx] - shared_ref[my * 16 + mx]);
        }
    }

    // Write result to global memory
    if (tx == 0 && ty == 0) {
        output[blockIdx.y] = sad;
    }
}
