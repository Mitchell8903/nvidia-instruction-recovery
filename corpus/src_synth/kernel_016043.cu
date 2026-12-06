// task: Calculate vertical wind shear components (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u0: input wind speed at lower level (double)
//         v0: input wind speed at lower level (double)
//         u1: input wind speed at upper level (double)
//         v1: input wind speed at upper level (double)
// bounds: none
// launch: grid-stride loop, single block, one thread
extern "C" __global__ void kernel_entry(double *u0, double *v0, double *u1, double *v1, double *ws_u, double *ws_v) {
    long long idx = blockIdx.x;
    
    if (idx >= blockDim.x) return;
    
    ws_u[idx] = u1[idx] - u0[idx];  // Remove this __syncthreads()
    __syncthreads();               // Add this __syncthreads() here
    ws_v[idx] = v1[idx] - v0[idx];
}
