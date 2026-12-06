// task: Accumulate gradients for LSTM W_xi using atomic adds with float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data (char*), weight: LSTM W_xi weights (float*), grad_out: gradient output (float*)
// bounds: input length is a multiple of 4, batch size is positive, sequence length is positive
// launch: grid stride loop, block size is (32, 16)

extern "C" __global__ void kernel_entry(float* input, float* weight, float* grad_out) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int B = blockDim.y; // batch size
    const int S = gridDim.x * blockDim.x / 32; // sequence length

    __shared__ float s_weight[32];
    if (tid < 32) {
        s_weight[tid] = weight[bid + tid];
    }
    __syncthreads();

    for (int s = bid; s < S; s += gridDim.x * blockDim.x / 32) {
        const int idx = s * B + tid;
        if (idx < B) {
            atomicAdd(&grad_out[idx], input[idx] * s_weight[tid]);
        }
    }
}
