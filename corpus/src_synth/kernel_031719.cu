// task: Power quality event classification (neural network inference, half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* input_data,
    char* output_labels,
    int num_samples,
    int sample_size) {
    
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_samples)) return;

    float sum = 0.0f;
    for (int i = 0; i < sample_size; ++i) {
        short value = input_data[idx * sample_size + i];
        sum += static_cast<float>(value);
    }
    float average = sum / sample_size;

    output_labels[idx] = average > 128 ? 1 : 0;
}
