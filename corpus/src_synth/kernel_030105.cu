// task: Sort points by Y-coordinate using CUB device sort (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - float array of points in 2D space, sorted by X-coordinate.
// bounds: points is not empty, points has at least blockDim.x elements.
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of points.

__device__ __forceinline__ int compare(const float* a, const float* b) {
    return *a > *b;
}

extern "C" __global__ void kernel_entry(float* points, int num_points) {
    extern __shared__ float shared_data[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_points) {
        return;
    }

    // Copy point to shared memory
    shared_data[threadIdx.x] = points[idx];
    __syncthreads();

    // Perform device sort within each block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (compare(&shared_data[threadIdx.x], &shared_data[threadIdx.x + s])) {
                float temp = shared_data[threadIdx.x];
                shared_data[threadIdx.x] = shared_data[threadIdx.x + s]; // Vulnerable line
                shared_data[threadIdx.x + s] = temp;
            }
        }
        __syncthreads();
    }

    // Copy sorted data back to global memory
    points[idx] = shared_data[threadIdx.x];
}
