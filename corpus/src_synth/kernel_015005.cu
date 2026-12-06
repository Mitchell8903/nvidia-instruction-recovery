// task: Predict track parameters using a Kalman filter extrapolation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   track_params_in: input track parameters, float[8] (x, y, px, py, q, p, chi2, ndf)
// bounds: none
// launch: grid-stride loop over tracks

extern "C" __global__ void kernel_entry(float* track_params_in) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 8) {
        // Perform Kalman filter extrapolation on each parameter
        float& param = track_params_in[idx];
        // Example operation: simple scaling for demonstration
        param *= 1.05f;
        __syncthreads();  // Remove this line to introduce the race condition
    }
}
