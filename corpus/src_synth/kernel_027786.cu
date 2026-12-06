// task: Fused ME and MV prediction for 8x8 block (SAD, median predictor)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_me_pred: output buffer for motion estimation prediction
//         d_mv_pred: output buffer for motion vector prediction
//         h_me_input: input image for motion estimation
//         h_mv_input: input image for motion vector prediction
// bounds: 8x8 block size, index in global memory is [x, y]
// launch: grid-stride loop, no shared memory

extern "C" __global__ void kernel_entry(char* d_me_pred, char* d_mv_pred, const char* h_me_input, const char* h_mv_input) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 8 || y >= 8) return;

    int me_value = h_me_input[y * 64 + x];
    int mv_value = h_mv_input[y * 64 + x];

    d_me_pred[y * 8 + x] = static_cast<char>(me_value);
    d_mv_pred[y * 8 + x] = static_cast<char>(mv_value);

    __syncthreads();
}
