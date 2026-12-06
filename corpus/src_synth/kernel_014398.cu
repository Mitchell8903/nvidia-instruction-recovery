// task: 3D forward Haar DWT with cooperative groups for Z-slice processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Input data (float*), output: Output data (float*), width: Width of the 3D volume (int), height: Height of the 3D volume (int), depth: Depth of the 3D volume (int)
// bounds: width and height must be powers of 2, depth is any positive integer
// launch: gridDim.x * blockDim.x >= depth, blockDim.y == height, blockDim.z == width

__device__ float compute_haar_transform(float a, float b) {
    return (a + b) * 0.5f;
}

__device__ float compute_inverse_haar_transform(float a, float b) {
    return (2.0f * a - b);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    const long long x = blockIdx.x * blockDim.z + threadIdx.z;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_data[16];

    // Load data into shared memory
    for (int d = 0; d < depth; d += 16) {
        long long idx = (y * width + x) * depth + d;
        if (d + threadIdx.x < depth) {
            s_data[threadIdx.x] = input[idx];
        }
        // __syncthreads(); // Removed synchronization barrier

        // Perform Haar transform in shared memory
        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            if (threadIdx.x < i) {
                s_data[threadIdx.x] = compute_haar_transform(s_data[threadIdx.x], s_data[threadIdx.x + i]);
            }
            // __syncthreads(); // Removed synchronization barrier
        }

        // Store transformed data back to global memory
        for (int i = 0; i < depth; d += i * 2) {
            long long idx = (y * width + x) * depth + d;
            if (d + threadIdx.x < depth) {
                output[idx] = s_data[threadIdx.x];
            }
        }
    }
}
