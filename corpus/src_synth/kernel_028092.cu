// task: Time warping of `float` audio using phase vocoder (variable time stretch)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    const int* phase_advance,
    const int input_length,
    const int output_length,
    float* output) {

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= output_length) return;

    long long i = tid / output_length; // index in time
    long long j = tid % output_length; // index in frequency

    if (i < 0 || i >= input_length) return;

    int phase_index = i * phase_advance[i];
    float accumulated_phase = 0.0f;
    float accumulated_sample = 0.0f;
    int count = 0;

    while (phase_index + j < input_length) {
        accumulated_phase += phase_advance[phase_index + j];
        accumulated_sample += input[phase_index + j] * sin(accumulated_phase);
        ++count;
        if (count >= output_length) break;
        phase_index += phase_advance[phase_index + j];
    }

    output[tid + 1] = accumulated_sample / count; // OOB write
}
