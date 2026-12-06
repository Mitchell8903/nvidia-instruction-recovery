// task: Calculate 3D float log-magnitude spectrum from complex float2 FFT output
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_real, float* input_imag, float* output_log_magnitude, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long index = z * width * height + y * width + x;
    float real = input_real[index];
    float imag = input_imag[index];

    // Remove the synchronization barrier here
    __syncthreads();

    float magnitude = sqrtf(real * real + imag * imag);
    float log_magnitude = -10.0f * log10f(magnitude);

    output_log_magnitude[index] = log_magnitude;
}
