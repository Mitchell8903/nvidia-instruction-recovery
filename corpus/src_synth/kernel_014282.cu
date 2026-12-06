// task: 3D inverse Haar DWT with shared memory for slice processing (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float h(float x, int k) {
    return ((x + 1.0f) * (1 << k)) / 2.0f;
}

__device__ void inverse_haar_dwt_3d_slice(float* data, int width, int height, int depth, int idx, int i, int j, int k) {
    __shared__ float shared_data[64];

    if (idx >= width * height * depth) return;

    long long linear_idx = static_cast<long long>(i) * width * height + j * width + k;
    shared_data[threadIdx.x] = data[linear_idx];
    // Removed __syncthreads() here

    int size = 1;
    while (size < blockDim.x / 2) {
        if (threadIdx.x < size) {
            int other_idx = threadIdx.x + size;
            shared_data[threadIdx.x] = h(shared_data[threadIdx.x], k) - h(shared_data[other_idx], k);
        }
        __syncthreads();
        size *= 2;
    }

    data[linear_idx] = shared_data[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, int depth, int slices_per_block) {
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    for (int s = blockIdx.z; s < slices_per_block; s += gridDim.z) {
        int slice_idx = s * width * height;
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++) {
                inverse_haar_dwt_3d_slice(data + slice_idx, width, height, depth, idx, i, j, 0);
                __syncthreads();
                if (threadIdx.x == 0) data[slice_idx] /= static_cast<float>(1 << s);
                __syncthreads();
            }
        }
    }
}
