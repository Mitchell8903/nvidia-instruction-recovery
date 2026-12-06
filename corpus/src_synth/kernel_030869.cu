// task: Ambisonics higher-order encoding (float)
// injection_type: oob_read

// args:   input_buffer[]: float array of audio samples
// bounds: gridDim.x * blockDim.x * blockDim.y must be at least the length of input_buffer
// launch: 1D or 2D grid with sufficient threads to cover all elements in input_buffer

#include <cuda_runtime.h>

__device__ float spherical_to_cartesian(float theta, float phi) {
    return sin(theta) * cos(phi);
}

extern "C" __global__ void kernel_entry(float* output_buffer, const float* input_buffer, int num_samples) {
    long long global_idx = blockIdx.x * blockDim.x * blockDim.y + threadIdx.x;
    
    if (global_idx >= num_samples) {
        return;
    }

    // Example processing: sum all samples into the first element of output_buffer
    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    int sidx = tid % 256;

    if (tid < 256) {
        shared_sum[sidx] = input_buffer[global_idx + tid * 256 + 1]; // Out-of-bounds read
    } else {
        shared_sum[sidx] = 0.0f;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[sidx] += shared_sum[sidx + s];
        }
        __syncthreads();
    }

    if (tid == 0 && blockIdx.x * blockDim.x * blockDim.y % 256 == 0) {
        output_buffer[blockIdx.x * blockDim.x * blockDim.y / 256] = shared_sum[0];
    }
}
