// task: CEM calculate total harmonic distortion (THD) (float)
// injection_type: waw_data_race

// args:   input_signal[signal_len]: input audio signal, output_thd: output THD value (float)
// bounds: signal_len > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* input_signal, float* output_thd, int signal_len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= signal_len) return;

    // Calculate THD using a simple method
    float harmonic_sum = 0.0f;
    for (int i = 1; i < signal_len / 2; ++i) {
        harmonic_sum += input_signal[(idx + i * idx) % signal_len] * i;
    }

    output_thd[idx] = harmonic_sum / (signal_len - 1);
}
