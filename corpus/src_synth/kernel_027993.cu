// task: Cabinet simulation (float, FIR filter using pre-convolved impulse response from constant memory)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* input_signal, float* output_signal, const float* impulse_response, int n_samples, int filter_size) {
    extern __shared__ float shared_memory[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= n_samples) {
        return;
    }

    // Initialize shared memory
    shared_memory[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int j = 0; j < filter_size; ++j) {
        long long shared_idx = (threadIdx.x + j) % blockDim.x;
        if ((global_idx - j) >= 0 && (global_idx - j) < n_samples) {
            shared_memory[shared_idx] = input_signal[global_idx - j];
        }

        // Remove the __syncthreads() here to introduce a raw data race
        if (j >= threadIdx.x) {
            float value = shared_memory[shared_idx] * impulse_response[j - threadIdx.x];
            atomicAdd(&output_signal[global_idx], value);
        }
    }
}
