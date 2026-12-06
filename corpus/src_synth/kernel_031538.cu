// task: Power injection derivative w.r.t. angle (dP/d_delta, double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   dP_d_delta - output array to store the derivatives
// bounds: dP_d_delta is a pointer to an array of doubles with size at least gridDim.x * blockDim.x
// launch: Grid-stride loop over dP_d_delta, block size up to 256

__device__ double computeDerivative(double angle) {
    // Example derivative computation, replace with actual formula
    return sin(angle);
}

extern "C" __global__ void kernel_entry(double* dP_d_delta, const double* angles, int numAngles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(numAngles)) {
        // Remove the atomic guard to introduce a WAW race
        dP_d_delta[idx] = computeDerivative(angles[idx]);
    }
}
