// task: Object centroid calculation (int, moment-based, reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input 2D array of point coordinates [x, y]
// bounds: grid size matches number of points, block size must be power of two
// launch: gridDim.x * blockDim.x == number of points

__device__ float reduce(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(const int* points, int num_points, float* centroids) {
    extern __shared__ float shared_data[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = static_cast<float>(points[idx * 2]);
    float y = static_cast<float>(points[idx * 2 + 1]);

    // Initialize shared memory
    shared_data[threadIdx.x] = 0.0f;
    __syncthreads();

    // Swap the order of the read and write to introduce a WAR race
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    shared_data[threadIdx.x] = x * x + y * y; // Calculate moment

    // Write result to global memory
    if (threadIdx.x == 0) {
        centroids[blockIdx.x * 2] = static_cast<float>(blockIdx.x);
        centroids[blockIdx.x * 2 + 1] = shared_data[0];
    }
}
