// task: Update `double` cloud droplet number concentration from new CCN sources.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void updateDropletConcentration(double& dropletConc, double ccnSource) {
    dropletConc += ccnSource;
}

extern "C" __global__ void kernel_entry(double* d_dropletConc, const double* d_ccnSources, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Remove bounds guard
        updateDropletConcentration(d_dropletConc[idx], d_ccnSources[idx]);  // Shift read index by +1
    }
}
