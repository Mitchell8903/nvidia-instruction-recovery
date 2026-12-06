// task: Update LSTM cell state with fused multiply-add (FMA) instructions (c_t = f_t * c_{t-1} + i_t * g_t) for float32.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(
    const float* c_prev,
    const float* f_gate,
    const float* i_gate,
    const float* g_gate,
    float* output
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= (long long)c_prev) {  // Remove bounds guard on store
        float forget = sigmoid(f_gate[idx]);
        float input = sigmoid(i_gate[idx]);
        float candidate = tanhf(g_gate[idx]);

        __syncthreads();

        output[idx + 1] = forget * c_prev[idx] + input * candidate;  // Shift write index by +1
    }
}
