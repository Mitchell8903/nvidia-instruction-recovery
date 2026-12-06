// task: Compute local maximum of 3D volume using warp primitives (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input 3D volume (float)
// bounds: gridDim.x * blockDim.x must be >= width, gridDim.y * blockDim.y must be >= height, gridDim.z * blockDim.z must be >= depth
// launch: dynamic launch with varying thread block sizes

extern "C" __global__ void kernel_entry(float* data) {
    int width = 8;
    int height = 8;
    int depth = 8;

    // Compute global index
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Initialize local maximum
    float max_val = data[z * width * height + y * width + x]; // oob_read here

    // Compare with neighboring elements within the same warp
    __shared__ float shared_data[32];
    int idx = threadIdx.x % 16; // Assuming blockDim.x is a power of 2 for simplicity
    shared_data[idx] = max_val;

    __syncthreads();

    for (int s = 8; s > 0; s >>= 1) {
        if (idx < s) {
            shared_data[idx] = fmaxf(shared_data[idx], shared_data[idx + s]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    data[z * width * height + y * width + x] = shared_data[0];
}
