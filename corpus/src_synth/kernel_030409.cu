// task: MoM compute radar cross section (complex float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to input complex float data
// bounds: data is at least width * height elements
// launch: grid-stride loop over 2D array, block size can vary
extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        long long linear_idx = static_cast<long long>(idy) * width + idx;
        float real_part = data[linear_idx];
        float imag_part = data[linear_idx + 1];

        // Example computation: multiply by a constant factor
        real_part *= 2.0f;
        imag_part *= 3.0f;

        // Store the result back to memory without synchronization
        data[linear_idx] = real_part; // WAR vulnerability here
        data[linear_idx + 1] = imag_part; // WAR vulnerability here
    }
}
