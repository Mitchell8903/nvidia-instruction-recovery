// task: Pack 256-bit dHash from 32x32 boolean array using cooperative groups for bit manipulation
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(void* output, const char* input, int width, int height) {
    unsigned long long dhash = 0;
    
    // Calculate global coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Bounds check
    if (x >= width || y >= height) return;
    
    // Calculate pixel offsets
    const char* row_start = input + y * width;
    const char* pixel = row_start + x;
    
    // Pack 32x32 boolean array into a 256-bit dHash using cooperative groups
    __shared__ char shared[1024]; // Shared memory to hold the local data
    int idx = threadIdx.x * blockDim.y + threadIdx.y;
    shared[idx] = *pixel;
    
    __syncthreads();
    
    if (blockDim.x > 32) {
        for (int stride = blockDim.x / 2; stride > 16; stride >>= 1) {
            if (threadIdx.x < stride) {
                shared[idx] |= shared[idx + stride];
            }
            __syncthreads();
        }
    }
    
    if (blockDim.y > 32) {
        for (int stride = blockDim.y / 2; stride > 16; stride >>= 1) {
            if (threadIdx.y < stride) {
                shared[idx] |= shared[idx + stride * blockDim.x];
            }
            __syncthreads();
        }
    }
    
    int row_stride = blockDim.y * blockDim.x;
    for (int i = 0; i < 16; ++i) {
        dhash |= (shared[i] << (i * 4));
    }
    
    // Write the result to global memory
    long long* out_ptr = reinterpret_cast<long long*>(output);
    *out_ptr = dhash; // Injected non-atomic write
}
