// task: Ultrasound beamforming, float, synthetic aperture reconstruction
// injection_type: safe

#include <cuda_runtime.h>

// args:   data_in: input time-domain signal from transducer array
//         weights: steering vector for each delay line
//         data_out: output spatially reconstructed image
// bounds: data_in is 2D [num_elements, num_time_samples]
//         weights is 3D [num_elements, num_delay_lines, num_time_samples]
//         data_out is 2D [num_delay_lines, num_time_samples]
// launch: gridDim.x = num_delay_lines, blockDim.x = num_time_samples

__device__ float dot_product(float* a, float* b, int len) {
    float result = 0.0f;
    for (int i = 0; i < len; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* data_in, float* weights, float* data_out, int num_elements, int num_time_samples, int num_delay_lines) {
    int delay_line = blockIdx.x;
    int time_sample = threadIdx.x;

    if (delay_line >= num_delay_lines || time_sample >= num_time_samples) return;

    float sum = 0.0f;
    for (int element = 0; element < num_elements; ++element) {
        sum += dot_product(&data_in[element * num_time_samples + time_sample], &weights[element * num_delay_lines * num_time_samples + delay_line * num_time_samples], num_time_samples);
    }

    data_out[delay_line * num_time_samples + time_sample] = sum;
}
