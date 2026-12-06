// task: Apply sinusoidal liftering to 20 half MFCCs (L=22)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 20) return;

    float lifted_value = sin(input_data[index] * M_PI / 180.0f);
    // Removed __syncthreads() to introduce WAR data race
    output_data[index] = lifted_value;
}
