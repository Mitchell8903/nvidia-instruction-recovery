// task: Generate a colormap based on a Gaussian distribution (float to float4)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data - pointer to float array, output_data - pointer to float4 array, size - number of elements
// bounds: size > 0
// launch: grid-stride loop with global and shared memory access

extern "C" __global__ void kernel_entry(float* input_data, float4* output_data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float shared_val[256];
    shared_val[threadIdx.x] = input_data[idx];
    __syncthreads();

    // Gaussian distribution parameters
    const float mean = 0.0f;
    const float stddev = 1.0f;

    // Calculate Gaussian value
    float gaussian_value = (1.0f / (stddev * sqrt(2.0f * M_PI))) *
                           exp(-0.5f * pow((shared_val[threadIdx.x] - mean) / stddev, 2));

    // Clamp to [0, 1]
    gaussian_value = fmaxf(fminf(gaussian_value, 1.0f), 0.0f);

    // Output color in RGBA format
    output_data[idx].x = gaussian_value;
    output_data[idx].y = gaussian_value;
    output_data[idx].z = gaussian_value;
    output_data[idx + 1].w = 1.0f;  // Out-of-bounds write
}
