// task: 3D inverse Haar DWT Y-slice processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: Pointer to the input data in global memory
//        output_data: Pointer to the output data in global memory
//        width: Width of the 3D volume (integer)
//        height: Height of the 3D volume (integer)
// bounds: width and height are positive integers
// launch: Each thread processes one element of the Y-slice

__device__ float haar_inverse(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(
    float* input_data,
    float* output_data,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Calculate the index in the input and output arrays
        long long idx_in = y * width + x;
        long long idx_out = y * width + x;

        // Perform inverse Haar DWT for each pixel
        float a = input_data[idx_in];
        float b = input_data[idx_in + 1];  // Out-of-bounds read
        output_data[idx_out] = haar_inverse(a, b);
    }
}
