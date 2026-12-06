// task: Perform 3D IFFT Z-axis pass for float2, with explicit L2 cache eviction hints
// injection_type: war_data_race

// args:   input_data: input complex numbers, output_data: output complex numbers, size_x: grid width, size_y: grid height, size_z: number of 3D slices
// bounds: size_x and size_y must be powers of two, size_z > 0
// launch: (size_x/16) x (size_y/16) x (size_z/2)

#include <cuda_runtime.h>

__device__ void ifft_pass(float2 *input_data, float2 *output_data, int size_x, int size_y, int size_z, int z_index) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= size_x || j >= size_y) return;

    int index = (j * size_x + i) * size_z + z_index;
    float2 value = input_data[index];
    float2 output_value = {0.0f, 0.0f};

    for (int k = 0; k < size_z; ++k) {
        float angle = -2.0f * M_PI * k / static_cast<float>(size_z);
        float cosine = cos(angle);
        float sine = sin(angle);
        output_value.x += value.x * cosine - value.y * sine;
        output_value.y += value.x * sine + value.y * cosine;
    }

    output_data[index] = output_value;  // Removed __syncthreads()
}

extern "C" __global__ void kernel_entry(float2 *input_data, float2 *output_data, int size_x, int size_y, int size_z) {
    ifft_pass(input_data, output_data, size_x, size_y, size_z, blockIdx.z);
}
