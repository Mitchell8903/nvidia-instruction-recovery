// task: Batched 2D FFT for multiple seismic slices, single precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input seismic slices, size: [batch_size, height, width], stride: [batch_stride, height_stride, width_stride]
// bounds: batch_size > 0, height > 0, width > 0
// launch: grid_dim = (width / blockDim.x + 1) * (height / blockDim.y + 1), block_dim = (blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(float* data, int batch_size, int height, int width, int batch_stride, int height_stride, int width_stride) {
    int batch_idx = blockIdx.z * blockDim.z + threadIdx.z;
    int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || row_idx >= height || col_idx >= width) return;

    // Perform 2D FFT on the slice
    for (int k = 0; k <= width / 2; ++k) { // Out-of-bounds write here
        int idx1 = batch_idx * batch_stride + row_idx * height_stride + col_idx;
        int idx2 = batch_idx * batch_stride + row_idx * height_stride + (width - k - 1);
        float temp_real = data[idx1] * cos(2.0f * M_PI * k / width) + data[idx2] * sin(2.0f * M_PI * k / width);
        float temp_imag = -data[idx1] * sin(2.0f * M_PI * k / width) + data[idx2] * cos(2.0f * M_PI * k / width);
        data[idx2] = -temp_real * sin(2.0f * M_PI * k / width) + temp_imag * cos(2.0f * M_PI * k / width);
        data[idx1] = temp_real * cos(2.0f * M_PI * k / width) + temp_imag * sin(2.0f * M_PI * k / width);
    }
}
