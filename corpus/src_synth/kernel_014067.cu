// task: Float 1D Inverse Wavelet Packet Reconstruction (single level)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float inverse_wavelet_packet(float* data, int size) {
    if (size <= 1) return data[0];

    int half_size = size / 2;
    __shared__ float shared_data[512];
    int tid = threadIdx.x;

    // Load data into shared memory
    if (tid < size) {
        shared_data[tid] = data[tid];
    }
    __syncthreads();

    // Inverse wavelet transform
    for (int stride = 1; stride < half_size; stride *= 2) {
        if ((tid & (stride * 2 - 1)) == 0) {
            float a = shared_data[tid]; // Original line
            float b = shared_data[tid + stride]; // Original line
            shared_data[tid] = a - b;
            shared_data[tid + stride] = a + b;
        }
        __syncthreads();
    }

    // Reduce to single value
    for (int s = half_size / 2; s > 0; s /= 2) {
        if (tid < s) {
            float tmp = shared_data[tid];
            shared_data[tid] += shared_data[tid + s];
            shared_data[tid + s] = tmp;
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        data[0] = shared_data[0];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        output[tid] = inverse_wavelet_packet(input + tid, size);
    }
}
