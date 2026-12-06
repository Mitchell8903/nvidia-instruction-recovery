// task: Batched 1024-point real-to-complex FFT for half frames (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input_real, 
    const float* input_imag, 
    float* output_real, 
    float* output_imag, 
    int batch_size, 
    int num_points) {
    
    // args:   input_real - Pointer to the real part of the input data
    //         input_imag - Pointer to the imaginary part of the input data
    //         output_real - Pointer to store the real part of the output data
    //         output_imag - Pointer to store the imaginary part of the output data
    //         batch_size - Number of FFTs to perform in parallel
    //         num_points - Number of points per FFT (1024 for half frames)
    // bounds: batch_size > 0, num_points = 1024
    // launch: gridDim.x * blockDim.x >= batch_size

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int point_idx = 0;
        while (point_idx < num_points) {
            float real_part = input_real[idx * num_points + point_idx];
            float imag_part = input_imag[idx * num_points + point_idx];

            // Perform FFT computation here
            // For simplicity, this example only copies the data to output without actual FFT

            // Inject WAW race by removing atomicity and serialisation
            output_real[idx * num_points + point_idx] = real_part;
            output_imag[idx * num_points + point_idx] = imag_part;

            ++point_idx;
        }
    }
}
