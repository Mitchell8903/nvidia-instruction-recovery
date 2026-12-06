// task: Compute `double` sea ice thickness distribution from ridging and rafting.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ double compute_thickness(double ridging, double rafting) {
    return ridging + rafting;
}

extern "C" __global__ void kernel_entry(double *thicknesses, const double *ridgings, const double *raftings, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= n) {  // OOB WRITE vulnerability
        thicknesses[idx] = compute_thickness(ridgings[idx], raftings[idx]);
    }
}
