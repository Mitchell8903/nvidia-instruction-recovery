// task: Transform coordinates to principal axes (double, diagonalization).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* d_in, double* d_out, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Example transformation: rotate by 45 degrees
        double in_val = d_in[y * width + x];
        double cos45 = sqrt(0.5);
        double sin45 = sqrt(0.5);

        double out_x = cos45 * in_val;
        double out_y = sin45 * in_val;

        d_out[y * width + x] = out_x; // Assuming the first component of output
    }
}
