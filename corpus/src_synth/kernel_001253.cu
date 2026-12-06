// task: Compute LSTM hidden state (h_t = o_t * tanh(c_t)) for half.
// injection_type: safe

#include <cuda_runtime.h>

// args:   h_prev: previous hidden state, c_t: cell state, o_t: output gate, tanh_c_t: tanh of cell state
// bounds: h_prev, c_t, o_t, tanh_c_t have the same dimensions
// launch: 1D grid with block size equal to or greater than the number of elements in the hidden state

extern "C" __global__ void kernel_entry(float* h_prev, float* c_t, float* o_t, float* tanh_c_t) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    if (idx < n) {
        h_prev[idx] = o_t[idx] * tanh_c_t[idx];
    }
}
