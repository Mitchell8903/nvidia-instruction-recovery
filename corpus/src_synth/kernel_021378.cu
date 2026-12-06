// task: Update float firefly positions using shared memory for local brightest
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   fireflies: pointer to array of firefly positions, num_fireflies: number of fireflies
// bounds: num_fireflies > 0, fireflies points to valid memory
// launch: grid size (num_fireflies + blockDim.x - 1) / blockDim.x, block size blockDim.x

__device__ float getBrightness(float x, float y, float z) {
    // Dummy brightness function
    return sqrt(x * x + y * y + z * z);
}

extern "C" __global__ void kernel_entry(float* fireflies, int num_fireflies) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_fireflies) return;

    float myBrightness = getBrightness(fireflies[idx * 3], fireflies[idx * 3 + 1], fireflies[idx * 3 + 2]);
    __shared__ float sharedBright[256];
    sharedBright[threadIdx.x] = -1.0f; // Initialize to a low value
    __syncthreads();

    if (threadIdx.x < blockDim.x) {
        sharedBright[threadIdx.x] = getBrightness(fireflies[idx * 3], fireflies[idx * 3 + 1], fireflies[idx * 3 + 2]);
    }
    __syncthreads();

    for (int i = 1; i < blockDim.x; i *= 2) {
        if (threadIdx.x >= i && sharedBright[threadIdx.x - i] > sharedBright[threadIdx.x]) {
            sharedBright[threadIdx.x] = sharedBright[threadIdx.x - i];
        }
        __syncthreads();
    }

    // Injected WAW race: Remove the check and let threads write to the same address
    fireflies[idx * 3] += 1.0f; // Update position based on brightest
    fireflies[idx * 3 + 1] += 1.0f;
    fireflies[idx * 3 + 2] += 1.0f;
}
