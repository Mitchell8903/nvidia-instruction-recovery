// task: Fit muon tracks using a Kalman filter prediction step (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x_prev: previous track position (float)
//         v_prev: previous track velocity (float)
//         dt:     time step for prediction (float)
// bounds: None
// launch: Grid-stride loop over all threads

__device__ float predict_position(float x_prev, float v_prev, float dt) {
    return x_prev + v_prev * dt;
}

extern "C" __global__ void kernel_entry(const float* x_prev, const float* v_prev, float* x_pred, const float dt, int n_tracks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n_tracks) return;

    x_pred[idx] = predict_position(x_prev[idx], v_prev[idx], dt);
}
