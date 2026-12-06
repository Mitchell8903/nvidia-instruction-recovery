// task: Physical modeling synthesis - Karplus-Strong string algorithm (float, update delay line)
// injection_type: raw_data_race

// args:   in: input signal buffer, out: output signal buffer, delay_line: delay line buffer, delay_index: current delay line index, delay_length: length of the delay line, feedback: feedback coefficient
// bounds: 0 <= *in < sizeof(float), 0 <= *out < sizeof(float), 0 <= *delay_line < delay_length * sizeof(float), 0 <= *delay_index < delay_length, delay_length > 0, -1.0 <= *feedback <= 1.0
// launch: grid size (1), block size (1)

extern "C" __global__ void kernel_entry(float* in, float* out, float* delay_line, int delay_index, int delay_length, float feedback) {
    const int idx = threadIdx.x;
    
    if (idx < delay_length) {
        float sample = 0.0f;
        
        // Calculate sample using Karplus-Strong algorithm
        for (int i = -1; i >= -delay_length + 2; --i) {
            long long j = static_cast<long long>(delay_index) + i;
            if (j < delay_length && j >= 0) {
                sample += delay_line[j % delay_length];
            }
        }
        
        sample *= feedback / static_cast<float>(delay_length);
        out[idx] = in[idx]; // Race condition introduced here
        delay_line[idx] = sample;
    }
}
