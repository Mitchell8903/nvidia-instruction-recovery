// task: Compute RNN backward pass with recurrent attention mechanism for float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   h_t: [out] Hidden state at time t (n, d)
//        dh_t: [in] Gradient of hidden state at time t (n, d)
//        W_hh: [in] Recurrent weight matrix (d, d)
//        dt: [in] Time step (int)
// bounds: n > 0, d > 0
// launch: gridDim.x = ceil(n / blockDim.x), blockDim.x >= 1

extern "C" __global__ void kernel_entry(float* h_t, const float* dh_t, const float* W_hh, int dt) {
    const int n = blockDim.x * gridDim.x;
    const int d = sizeof(W_hh) / sizeof(float) / n;

    if (dt < 0 || dt >= n) return; // Bounds check

    __shared__ float s_dh_t[256];
    s_dh_t[threadIdx.x] = dh_t[dt * d + threadIdx.x];
    __syncthreads();

    if (threadIdx.x % 2 == 0) {
        h_t[dt * d + threadIdx.x] -= W_hh[d * threadIdx.x + threadIdx.x] * s_dh_t[threadIdx.x];
    }
    __syncthreads();
}
