// task: Batched aHash for 64x64 float images targeting 8x8 output using shared memory for mean
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float mean(float* arr, int size) {
    __shared__ float shared[16];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < size) {
        shared[tid] = arr[gid];
    } else {
        shared[tid] = 0.0f;
    }
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }
    return shared[0];
}

extern "C" __global__ void kernel_entry(float* images, float* means) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= gridDim.x * blockDim.x) return;

    int img_size = 64 * 64;
    float* img_ptr = &images[batch_idx * img_size];

    // Calculate mean
    float local_mean = mean(img_ptr, img_size);

    __syncthreads(); // Ensure all means are computed before writing to global memory

    // Store the mean in the output array
    int out_idx = batch_idx;
    if (out_idx < blockDim.x * gridDim.x) {
        means[out_idx + 1] = local_mean; // Shifted by +1
    }
}
