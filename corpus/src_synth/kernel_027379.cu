// task: Reconstruct 4x4 Block from Prediction and Residual (H.264 style, int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pInPred: pointer to prediction block, pInRes: pointer to residual block, pOutBlock: pointer to output block
// bounds: Assume both input blocks are 4x4 and aligned on 16-byte boundaries
// launch: Launch with grid size (1,1) and block size (16,16)
extern "C" __global__ void kernel_entry(int* pInPred, int* pInRes, int* pOutBlock) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 4 || y >= 4) return; // Bounds check

    __shared__ int sPred[16];
    __shared__ int sRes[16];

    const int predIdx = y * 4 + x;
    const int resIdx = predIdx; // Residual is also in the same order as prediction

    sPred[threadIdx.y * blockDim.x + threadIdx.x] = pInPred[predIdx];
    sRes[threadIdx.y * blockDim.x + threadIdx.x] = pInRes[resIdx];

    // Removed __syncthreads()

    const int outIdx = y * 4 + x;
    pOutBlock[outIdx] = sPred[outIdx] + sRes[outIdx];
}
