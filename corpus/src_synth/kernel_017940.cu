// task: Estimate robot state using an extended Kalman filter step (float, matrix operations).
// injection_type: safe

#include <cuda_runtime.h>

// args:   P: state covariance matrix (2x2), F: state transition matrix (2x2), H: observation matrix (1x2), Q: process noise covariance (2x2), R: measurement noise covariance (1x1), u: control input vector (2x1), z: measurement vector (1x1)
// bounds: P, F, H, Q, R are 2x2 matrices, u and z are vectors with appropriate dimensions
// launch: Grid-stride loop over rows of P and state vector

extern "C" __global__ void kernel_entry(float* P, float* F, float* H, float* Q, float* R, float* u, float* z) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < 2) {
        // Compute state transition
        float x_pred[2];
        for (int i = 0; i < 2; ++i) {
            x_pred[i] = F[row * 2 + i] * u[i];
        }

        // Update covariance matrix
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                P[row * 2 + j] = F[row * 2 + i] * Q[i * 2 + j] * F[row * 2 + j];
            }
        }

        // Compute Kalman gain
        float K[1];
        for (int i = 0; i < 1; ++i) {
            K[i] = P[row * 2] * H[i] / (H[0] * P[row * 2] + R[0]);
        }

        // Update state estimate
        float x_est[2];
        for (int i = 0; i < 2; ++i) {
            x_est[i] = x_pred[i] + K[0] * (z[i] - H[i] * x_pred[i]);
        }

        // Update covariance matrix
        float P_new[1];
        P_new[0] = (1.0f - K[0] * H[0]) * P[row * 2];

        // Store updated state and covariance
        atomicAdd(P + row * 2, P_new[0]);
    }
}
