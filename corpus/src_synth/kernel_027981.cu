// task: Noise gate (float, thresholding based on RMS, attack, release)
// injection_type: war_data_race

// args:   in_data: input audio data (float*), threshold: RMS threshold (float), attack_time: attack time in samples (int), release_time: release time in samples (int)
// bounds: gridDim.x * blockDim.x == number of audio samples, blocksize must be power of 2
// launch: ensure that threads per block is a power of 2

extern "C" __global__ void kernel_entry(float* in_data, float threshold, int attack_time, int release_time) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_samples = gridDim.x * blockDim.x;

    extern __shared__ float shared_rms[];
    float rms = 0.0f;

    // Calculate RMS for the current thread
    if (idx < n_samples) {
        float sample = in_data[idx];
        rms += sample * sample;
    }

    // Reduce RMS across threads in shared memory
    int tid = threadIdx.x;
    while (tid > 1) {
        if (tid % 2 == 0)
            shared_rms[tid / 2] += shared_rms[tid];
        tid >>= 1;
    }
    __syncthreads();

    // Write the result to global memory
    if (threadIdx.x == 0) {
        shared_rms[0] = sqrtf(shared_rms[0] / n_samples);
    }

    __syncthreads();  // Remove this barrier

    // Apply noise gate
    float gain = in_data[idx] > threshold ? 1.0f : 0.0f;
    in_data[idx] *= gain;

    __syncthreads();  // Add a new barrier here

    if (threadIdx.x == 0) {
        in_data[idx] = shared_rms[0];
    }
}
