// task: Image downsampling (uint8, simple average + subsample 2x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input image data, width: input image width, height: input image height, out: output image data, stride_in: input image row stride, stride_out: output image row stride
// bounds: width and height must be even numbers
// launch: gridDim.x * blockDim.x >= width / 2 && gridDim.y * blockDim.y >= height / 2

extern "C" __global__ void kernel_entry(const unsigned char* in, int width, int height, unsigned char* out, int stride_in, int stride_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width / 2 || y >= height / 2) return;

    __shared__ unsigned char shared[4];

    const int idx_in = (y * stride_in + x) << 1;
    const int idx_out = (y >> 1) * stride_out + (x >> 1);

    unsigned int sum = 0;

    if (x < width - 1 && y < height - 1) {
        shared[0] = in[idx_in];
        shared[1] = in[idx_in + 2];
        shared[2] = in[idx_in + stride_in * 2];
        shared[3] = in[idx_in + stride_in * 2 + 2];
        __syncthreads();

        sum += (shared[0] + shared[1] + shared[2] + shared[3]) >> 2;
    }

    if (x < width - 2 && y < height - 1) {
        shared[0] = in[idx_in + 4];
        shared[1] = in[idx_in + 6];
        shared[2] = in[idx_in + stride_in * 4];
        shared[3] = in[idx_in + stride_in * 4 + 6];
        __syncthreads();

        sum += (shared[0] + shared[1] + shared[2] + shared[3]) >> 2;
    }

    if (x < width - 1 && y < height - 2) {
        shared[0] = in[idx_in + stride_in * 4 + 4];
        shared[1] = in[idx_in + stride_in * 4 + 6];
        shared[2] = in[idx_in + stride_in * 8];
        shared[3] = in[idx_in + stride_in * 8 + 2];
        __syncthreads();

        sum += (shared[0] + shared[1] + shared[2] + shared[3]) >> 2;
    }

    if (x < width - 2 && y < height - 2) {
        shared[0] = in[idx_in + stride_in * 4 + 8];
        shared[1] = in[idx_in + stride_in * 4 + 10];
        shared[2] = in[idx_in + stride_in * 12];
        shared[3] = in[idx_in + stride_in * 12 + 2];
        __syncthreads();

        sum += (shared[0] + shared[1] + shared[2] + shared[3]) >> 2;
    }

    out[idx_out + 1] = static_cast<unsigned char>(sum / 8);  // Injected oob_write
}
