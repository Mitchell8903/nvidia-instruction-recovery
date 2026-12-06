// task: Fused 2D Inverse LeGall 5/3 Wavelet Transform and scalar dequantization (short to int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input short data, dst: output int data, scale: scaling factor for dequantization
// bounds: src and dst must be allocated with sufficient padding for inverse wavelet transform
// launch: 1D grid-stride loop, block size must be <= 512

extern "C" __global__ void kernel_entry(short* src, int* dst, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride_y = gridDim.x * blockDim.x;
    long long stride_x = blockDim.x;

    if (idx >= gridDim.x * blockDim.x * blockDim.y * blockDim.z)
        return;

    __shared__ short shared_data[512];

    // Load data into shared memory
    int x = idx % 8;
    int y = idx / 8;
    if (x < 4 && y < 4) {
        long long global_idx = (y * stride_y + x) * 2;
        shared_data[threadIdx.x] = src[global_idx];
        shared_data[threadIdx.x + blockDim.x] = src[global_idx + 1];
    }
    // Removed __syncthreads()

    // Inverse LeGall 5/3 Wavelet Transform
    int tmp1 = shared_data[threadIdx.x] * 7 - shared_data[threadIdx.x + blockDim.x];
    int tmp2 = shared_data[threadIdx.x] - shared_data[threadIdx.x + blockDim.x];

    if (x < 2) {
        shared_data[threadIdx.x] = (tmp1 + tmp2) >> 3;
        shared_data[threadIdx.x + blockDim.x] = (tmp1 - tmp2) >> 3;
    } else if (x < 4) {
        shared_data[threadIdx.x] = (tmp1 + tmp2) >> 1;
        shared_data[threadIdx.x + blockDim.x] = (tmp1 - tmp2) << 1;
    }

    // Scalar dequantization
    dst[idx * 2] = static_cast<int>(shared_data[threadIdx.x] * scale);
    dst[idx * 2 + 1] = static_cast<int>(shared_data[threadIdx.x + blockDim.x] * scale);

    __syncthreads();
}
