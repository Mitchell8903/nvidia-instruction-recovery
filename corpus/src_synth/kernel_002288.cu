// task: Compute 2D batched C2R float IFFT with zero-padding to a specific dimension
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input complex 2D array of size (batch_size, padded_height, padded_width), 
//        batch_size: number of batches,
//        height: original image height,
//        width: original image width,
//        output: output real 2D array of size (batch_size, height, width),
// bounds: data and output are valid pointers. batch_size, height, width are positive integers.
// launch: gridDim.x = ceil(batch_size / blockDim.x), 
//         blockDim.x is a power of two,
//         gridDim.y = ceil(padded_height / blockDim.y), 
//         blockDim.y is a power of two,
//         gridDim.z = 1
extern "C" __global__ void kernel_entry(float2* data, int batch_size, int height, int width, float* output) {
    const int batch_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_id >= batch_size) return;

    const int padded_height = gridDim.y * blockDim.y;
    const int padded_width = padded_height;

    const int h = blockIdx.y * blockDim.y + threadIdx.y;
    if (h >= height) return;

    const int w = threadIdx.z;
    if (w >= width) return;

    // Zero-padding to full size
    float2 complex_val = make_float2(0.0f, 0.0f);
    if (h < padded_height && w < padded_width) {
        complex_val = data[batch_id * padded_height * padded_width + h * padded_width + w];
    }

    // Perform IFFT on the zero-padded array
    // Assume IFFT is implemented elsewhere and available in scope

    // Write result to output
    __syncthreads(); // Remove this barrier to introduce WAR race
    output[batch_id * height * width + h * width + w] = complex_val.x;
}
