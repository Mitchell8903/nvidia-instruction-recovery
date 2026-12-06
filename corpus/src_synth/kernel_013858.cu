// task: Float 1D Kalman filter update step
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float* prev_state, float* prev_covariance, float measurement, float measurement_noise, float dt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory for state and covariance
    __shared__ float s_prev_state[1];
    __shared__ float s_prev_covariance[1];

    s_prev_state[0] = prev_state[idx];
    s_prev_covariance[0] = prev_covariance[idx * 2];

    // Remove the synchronization barrier to introduce WAR data race
    // __syncthreads();

    // Kalman filter update step
    float predicted_state = s_prev_state[0] + dt * s_prev_state[0];
    float predicted_covariance = s_prev_covariance[0] + dt * s_prev_covariance[0];

    float kalman_gain = predicted_covariance / (predicted_covariance + measurement_noise);
    float updated_state = predicted_state + kalman_gain * (measurement - predicted_state);
    float updated_covariance = (1.0f - kalman_gain) * predicted_covariance;

    prev_state[idx] = updated_state;
    prev_covariance[idx * 2] = updated_covariance;
}
