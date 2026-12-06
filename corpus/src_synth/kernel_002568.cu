// task: Perform 2D C2R IFFT final output scaling and reordering for double (matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input complex data, out_data - output real data
// bounds: none
// launch: grid stride loop with dynamic shared memory size
extern "C" __global__ void kernel_entry(double* in_data, double* out_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Perform final output scaling and reordering
    out_data[y * width + x] = in_data[(y * width + x) * 2] / (width * height);
    out_data[y * width + x + 1] = 0;  // Out-of-bounds write
}
