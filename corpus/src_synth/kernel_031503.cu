// task: Evaluate capillary diffusion coefficient (double, P_c derivative times mobility)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   P_c: double, input pressure difference
// bounds: none
// launch: grid-stride loop over single block

extern "C" __global__ void kernel_entry(double *P_c) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) {
        P_c[idx] = idx; // WAW race introduced here
    }
}
