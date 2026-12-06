// task: JFA initialization: mark site pixels with float coordinates, store packed `uint`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   n: number of sites, x_coords: array of x coordinates (float), y_coords: array of y coordinates (float), output: array to store packed uints (unsigned int)
// bounds: n > 0, x_coords and y_coords have length n
// launch: grid size (1), block size (n)

extern "C" __global__ void kernel_entry(int n, float* x_coords, float* y_coords, unsigned int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Pack the float coordinates into a single uint
        // Assuming 16 bits for each coordinate after scaling and rounding
        const float scale_factor = 32768.0f; // Scale to fit in 16 bits
        const int x_packed = static_cast<int>(x_coords[idx] * scale_factor);
        const int y_packed = static_cast<int>(y_coords[idx] * scale_factor);
        output[idx] = (static_cast<unsigned int>(x_packed) << 16) | y_packed;
    }
}
