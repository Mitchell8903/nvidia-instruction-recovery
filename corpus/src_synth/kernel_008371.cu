// task: Mean Shift filter iteration `float` out-of-place
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data_in (input data), data_out (output data), weight_sum (weight sum), kernel_size (size of the kernel)
// bounds: data_in and data_out must be at least kernel_size x kernel_size elements wide
// launch: gridDim.x * blockDim.x >= kernel_size, gridDim.y * blockDim.y >= kernel_size

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, float* weight_sum, int kernel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= kernel_size || idy >= kernel_size) return;

    float sum_x = 0.0f, sum_y = 0.0f, weight_total = 0.0f;

    for (int i = -kernel_size / 2; i <= kernel_size / 2; ++i) {
        for (int j = -kernel_size / 2; j <= kernel_size / 2; ++j) {
            const int x = idx + i;
            const int y = idy + j;

            if (x >= 0 && x < kernel_size && y >= 0 && y < kernel_size) {
                sum_x += data_in[x * kernel_size + y];
                sum_y += data_in[x * kernel_size + y] * data_in[x * kernel_size + y];
                weight_total += 1.0f;
            }
        }
    }

    // Removed __syncthreads()
    data_out[idx * kernel_size + idy] = sum_x / weight_total;
    weight_sum[idx * kernel_size + idy] = weight_total;
}
