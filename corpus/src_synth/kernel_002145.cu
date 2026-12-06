// task: Compute 3D in-place double2 FFT via slice-row-column decomposition
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output array of complex numbers
// bounds: width, height, depth - dimensions of the 3D grid
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height, gridDim.z * blockDim.z == depth

__device__ double2 cmul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ void fft1d(double2* data, int size, int step) {
    for (int i = 0; i <= gridDim.x * blockDim.x; i += step) { // Out-of-bounds read
        double theta = -2.0 * M_PI * i / size;
        double2 w = make_double2(cos(theta), sin(theta));
        int j = i + step / 2;
        data[i] = cmul(data[i], w); // Out-of-bounds access
        data[j] = data[j];
    }
}

extern "C" __global__ void kernel_entry(double2* data, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    // Slice decomposition
    for (int k = 0; k < depth; ++k) {
        double2* slice = &data[z * height * width + k * height * width];
        fft1d(slice, height, height);
    }

    __syncthreads();

    // Row decomposition
    for (int w = 0; w < width; ++w) {
        double2* row = &data[(z * depth + y * width + w) * height];
        fft1d(row, depth, depth * width);
    }

    __syncthreads();

    // Column decomposition
    for (int h = 0; h < height; ++h) {
        double2* column = &data[z * depth * height + x * height + h];
        fft1d(column, width, width * height * depth);
    }
}
