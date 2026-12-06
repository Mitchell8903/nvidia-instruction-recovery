// task: Inter-frame prediction for 8x8 block (motion compensated, texture read)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   ref_frame[8][8]: reference frame, src_block[8][8]: source block to predict
// bounds: 0 <= i, j < 8 for both frames
// launch: grid size (1,1), block size (8,8)
extern "C" __global__ void kernel_entry(const float ref_frame[8][8], const float src_block[8][8], float *pred_block) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 8 && j < 8) {
        pred_block[j * 8 + i] = ref_frame[j][i]; // Removed __syncthreads() here
    }
}
