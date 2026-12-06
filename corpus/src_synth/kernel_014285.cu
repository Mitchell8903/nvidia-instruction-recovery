// task: 3D forward Haar DWT for low-pass X-slice (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float haar_filter(float a, float b) {
    return (a + b) / 2.0f;
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output,
    int width, 
    int height, 
    int depth
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z == 0) {
        // Calculate the indices for the input and output arrays
        long long idx_in = z * width * height + y * width + x;
        long long idx_out = z * width * height + y * width + x;

        // Perform the Haar DWT on the X-slice
        float lowpass = 0.0f;
        for (long long j = 0; j <= width; j += 2) { // <-- Out-of-bounds write here
            lowpass += input[idx_in + j];
        }
        lowpass /= static_cast<float>(width / 2);

        output[idx_out] = lowpass;
    }
}
