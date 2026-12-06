// task: Tone generation (float, sine wave, phase accumulator)
// injection_type: safe

// args:   phaseAccumulator: float*, frequency: float, sampleRate: int, numSamples: int, amplitude: float
// bounds: phaseAccumulator is writable; frequency and sampleRate are non-negative; numSamples > 0; amplitude is non-negative
// launch: (numBlocks, blockSize)

extern "C" __global__ void kernel_entry(float* phaseAccumulator, float frequency, int sampleRate, int numSamples, float amplitude) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numSamples)) {
        return;
    }

    // Calculate the current phase
    float phase = static_cast<float>(idx) * frequency / sampleRate;

    // Compute the sine of the phase and scale by amplitude
    phaseAccumulator[idx] = sinf(phase) * amplitude;
}
