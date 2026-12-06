// task: 1D inverse Haar DWT on float data (in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, int n) {
    __shared__ float sharedData[32];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Load data into shared memory
    sharedData[threadIdx.x] = data[idx];
    __syncthreads();

    // In-place inverse Haar DWT
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int peerIndex = threadIdx.x + s;
            float sum = sharedData[threadIdx.x] + sharedData[peerIndex];
            float diff = (sharedData[threadIdx.x] - sharedData[peerIndex]) * 0.5f;
            sharedData[threadIdx.x] = sum;
            sharedData[peerIndex] = diff;
        }
        __syncthreads();
    }

    // Write back to global memory
    data[idx + 1] = sharedData[threadIdx.x];  // Out-of-bounds write
}
