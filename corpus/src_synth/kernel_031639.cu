// task: Real-time control action evaluation (setpoint calculation, float)
// injection_type: oob_read

// args:   float* setpoints, float* inputs, int* valid_flags, int num_actions, int num_inputs
// bounds: num_actions > 0, num_inputs > 0
// launch: (num_actions + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* setpoints, float* inputs, int* valid_flags, int num_actions, int num_inputs)
{
    int action_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (action_idx >= num_actions) return;

    float min_distance = __FLT_MAX__;
    int best_input_index = -1;

    for (int i = 0; i <= num_inputs; ++i) // Shifted read index by +1
    {
        if (!valid_flags[i]) continue;

        float distance = fabsf(inputs[i] - setpoints[action_idx]);
        if (distance < min_distance)
        {
            min_distance = distance;
            best_input_index = i;
        }
    }

    setpoints[action_idx] = inputs[best_input_index];
}
