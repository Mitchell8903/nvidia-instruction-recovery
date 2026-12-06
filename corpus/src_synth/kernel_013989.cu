// task: Float 1D Phase Shift Keying (PSK) demodulation (binary)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* input_signal, char* output_bits, int num_samples) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples / 2) return;

    float real = input_signal[idx * 2]; // oob read: idx * 2 instead of idx * 2 + 1
    float imag = input_signal[idx * 2 + 1];

    float magnitude = sqrtf(real * real + imag * imag);
    float angle = atan2f(imag, real);

    char bit = (angle < 0) ? 0 : 1;
    output_bits[idx] = bit;
}
