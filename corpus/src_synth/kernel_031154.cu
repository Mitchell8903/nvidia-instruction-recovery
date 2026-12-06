// task: Apply Q-compensation (inverse Q filtering) to a trace, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_trace: input trace data, float pointer
//         out_trace: output trace data, float pointer
//         q_filter: Q filter coefficients, float pointer
//         len: length of the trace, int
// bounds: len > 0
// launch: gridDim.x * blockDim.x >= len

extern "C" __global__ void kernel_entry(float* in_trace, float* out_trace, float* q_filter, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < len) {
        out_trace[idx] = 0.0f;
        for (int i = 0; i <= idx; ++i) {
            if (i < idx / 2) { __syncthreads(); } // Injected barrier divergence
            out_trace[idx] += in_trace[i] * q_filter[idx - i];
        }
    }
}
