// task: Accumulate gradients for RNN W_hh using atomic adds with float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dW_hh (float*): Output gradient matrix to accumulate into.
//         dh_t (const float*): Hidden state of current time step.
//         dh_tm1 (const float*): Hidden state of previous time step.
// bounds: dW_hh is a square matrix with side length nh
// launch: Each thread processes one element of W_hh, assuming sufficient threads per block
extern "C" __global__ void kernel_entry(float* dW_hh, const float* dh_t, const float* dh_tm1) {
    const int nh = blockDim.x * gridDim.x; // Assume square matrix for simplicity
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= nh) return;

    dW_hh[idx] = dh_t[0] * dh_tm1[0];  // Injected WAW data race vulnerability
}
