// task: Perform a 3D Fast Fourier Transform inverse on complex data (complex<double>)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x <= width && y < height && z < depth) { // Out-of-bounds write vulnerability
        output[x + 1] = input[x + y * width + z * width * height]; // Shift index by +1
    }
}
