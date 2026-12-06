// task: Update particle charge values based on a reaction scheme (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* charges - array of particle charges
// bounds: charges is at least gridDim.x * blockDim.x elements long
// launch: 1D grid, 1D block

__device__ __forceinline__ double update_charge(double charge, int reaction) {
    switch (reaction) {
        case 0:
            return charge + 1.0;
        case 1:
            return charge - 1.0;
        default:
            return charge;
    }
}

extern "C" __global__ void kernel_entry(double* charges, int* reactions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    //int n = gridDim.x * blockDim.x;
    //if (idx >= n) return;

    double new_charge = update_charge(charges[idx], reactions[idx]);
    charges[idx] = new_charge;
}
