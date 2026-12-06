// task: Calculate instantaneous vehicle power output (float)
// injection_type: raw_data_race

// args:   float* power_output, const float* engine_speeds, const float* torque_values, int num_engines
// bounds: engine_speeds and torque_values must be at least num_engines in length
// launch: grid size * block size >= num_engines

extern "C" __global__ void kernel_entry(float* power_output, const float* engine_speeds, const float* torque_values, int num_engines) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_engines) {
        // Remove __syncthreads() to introduce a RAW race
        __threadfence();
        
        power_output[idx] = engine_speeds[idx] * torque_values[idx];
    }
}
