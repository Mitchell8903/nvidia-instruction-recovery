// task: Time stretcher (float, phase vocoder analysis, resynthesis with modified hop size)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int input_size, int hop_size, float stretch_factor) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(input_size)) return;

    long long stretched_index = static_cast<long long>(static_cast<double>(index) * stretch_factor);
    if (stretched_index < 0 || stretched_index >= input_size) return;

    output[index] = input[stretched_index]; // WAW race introduced: non-atomic write
}
