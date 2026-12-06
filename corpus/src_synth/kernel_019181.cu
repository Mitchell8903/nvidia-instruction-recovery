// task: Update motion estimates using kalman filter (sparse features, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_state: pointer to previous state vector, type float*
//         measurment: pointer to measurement vector, type float*
//         process_noise: pointer to process noise covariance matrix, type float*
//         measurement_noise: pointer to measurement noise covariance matrix, type float*
//         kalman_gain: pointer to Kalman gain matrix, type float*
//         state_estimate: pointer to state estimate vector, type float*
// bounds: prev_state has size 4, measurment has size 2, process_noise and measurement_noise are 2x2 matrices, kalman_gain is 2x4 matrix
// launch: grid stride loop over each feature; block size (1,1)
extern "C" __global__ void kernel_entry(float* prev_state, float* measurment, float* process_noise, float* measurement_noise, float* kalman_gain, float* state_estimate) {
    const int feature_idx = blockIdx.x;

    // Bounds check
    if (feature_idx >= 4) return;

    // Shared memory for intermediate calculations
    __shared__ float shared_state[2];
    __shared__ float shared_process_noise[4];
    __shared__ float shared_measurement_noise[4];
    __shared__ float shared_kalman_gain[8];

    // Load data into shared memory
    if (threadIdx.x == 0) {
        shared_state[0] = prev_state[feature_idx * 2 + 0];
        shared_state[1] = prev_state[feature_idx * 2 + 1];
        for (int i = 0; i < 4; ++i) {
            shared_process_noise[i] = process_noise[i];
            shared_measurement_noise[i] = measurement_noise[i];
            shared_kalman_gain[i] = kalman_gain[i * 2 + 0];
            shared_kalman_gain[i + 4] = kalman_gain[i * 2 + 1];
        }
    }

    // Kalman filter update
    float predicted_state[2];
    float innovation;
    float innovation_covariance;

    // Prediction step
    predicted_state[0] = shared_state[0] * shared_process_noise[0] + shared_state[1] * shared_process_noise[2];
    predicted_state[1] = shared_state[0] * shared_process_noise[1] + shared_state[1] * shared_process_noise[3];

    // Update step
    innovation = measurment[feature_idx] - (predicted_state[0] * shared_kalman_gain[0] + predicted_state[1] * shared_kalman_gain[4]);
    innovation_covariance = 1.0f / (shared_measurement_noise[0] + shared_kalman_gain[2] * shared_process_noise[2] * shared_kalman_gain[3] + shared_kalman_gain[6] * shared_process_noise[3] * shared_process_noise[3]);
    float kalman_gain_value = innovation_covariance * shared_kalman_gain[0];

    // Update state estimate
    state_estimate[feature_idx * 2 + 0] += kalman_gain_value * innovation;
    state_estimate[feature_idx * 2 + 1] += kalman_gain_value * innovation;

}
