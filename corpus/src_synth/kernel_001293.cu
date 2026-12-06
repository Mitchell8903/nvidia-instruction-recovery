// task: Fused element-wise multiplication and addition for LSTM cell state update (c_t = f_t * c_{t-1} + i_t * g_t) for float32.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* c_t,     // output: cell state at time t
    const float* f_t, // input: forget gate values (0 to 1)
    const float* c_prev, // input: previous cell state
    const float* i_t, // input: input gate values (0 to 1)
    const float* g_t, // input: candidate cell state
    int n)          // number of elements in the sequence
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // One out-of-bounds read introduced here
        c_t[idx] = f_t[idx] * c_prev[idx] + i_t[idx] * g_t[idx];
    }
}
