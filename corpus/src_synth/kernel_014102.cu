// task: Float 1D Phase Shift Keying (QPSK) demodulation (complex input, angle detection)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - complex input data (size: n), output: char* - demodulated bits (size: n/2)
// bounds: n must be even, each element of input is a complex number (real + imag parts)
// launch: gridDim.x * blockDim.x must >= n/4
extern "C" __global__ void kernel_entry(float* input, char* output) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int i = bid * 4 * blockDim.x + tid;

    if (i >= blockDim.x * gridDim.x * 4) return;

    float real = input[2 * i];
    float imag = input[2 * i + 1];

    // Calculate the angle
    float angle = atan2f(imag, real);

    // Quantize to one of four possible angles (0, pi/4, pi/2, 3pi/4)
    char bit = 0;
    if (angle < -0.7854) {
        bit = 3; // -111
    } else if (angle < -0.2356) {
        bit = 2; // -110
    } else if (angle < 0.2356) {
        bit = 1; // -101 or 101
    } else if (angle < 0.7854) {
        bit = 0; // -100 or 100
    }

    __syncthreads(); // Remove this barrier to introduce WAR

    // Pack two bits into one byte
    int output_idx = i / 2;
    char* output_ptr = output + output_idx;
    *output_ptr |= (bit << ((tid % 2) * 2));
}
