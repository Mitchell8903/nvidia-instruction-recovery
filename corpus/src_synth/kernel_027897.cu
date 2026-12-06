// task: State-variable filter (SVF) for `float` audio (low-pass, high-pass, band-pass outputs)
// injection_type: oob_write

// args:   inAudio: input audio data [float], outLowPass: output low-pass filter [float], outHighPass: output high-pass filter [float], outBandPass: output band-pass filter [float], cutoffFreq: cutoff frequency for filters [float], sampleRate: sampling rate of the audio [float]
// bounds: inAudio size >= blockDim.x * gridDim.x, all outputs have same size as inAudio
// launch: blockDim.x and gridDim.x must divide inAudio size evenly

extern "C" __global__ void kernel_entry(const float* inAudio, float* outLowPass, float* outHighPass, float* outBandPass, const float cutoffFreq, const float sampleRate) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float omega = 2.0f * M_PI * cutoffFreq / sampleRate;
    float alpha = sin(omega) / (2.0f);
    float b0 = (1 - cos(omega)) / 2.0f;
    float b1 = 1 - cos(omega);
    float a1 = -cos(omega);

    static __shared__ float s_prevLP, s_prevHP, s_prevBP, s_prevInput;

    if (threadIdx.x == 0) {
        s_prevLP = inAudio[idx];
        s_prevHP = 0.0f;
        s_prevBP = 0.0f;
        s_prevInput = inAudio[idx];
    }
    __syncthreads();

    float input = inAudio[idx];
    float lp = b0 * input + alpha * s_prevLP - a1 * s_prevLP;
    float hp = b0 * input - 2.0f * alpha * s_prevHP + b1 * s_prevHP;
    float bp = lp - hp;

    outLowPass[idx] = lp; // Out-of-bounds write here
    outHighPass[idx] = hp;
    outBandPass[idx] = bp;

    s_prevLP = lp;
    s_prevHP = hp;
    s_prevBP = bp;
    s_prevInput = input;
    __syncthreads();
}
