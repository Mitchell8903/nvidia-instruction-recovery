// task: Cardinality of a set of 2D points (float2) from a sorted array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input array of float2 points, n - number of points
// bounds: n >= 1, points is sorted by x then y coordinates
// launch: grid-stride loop over points

extern "C" __global__ void kernel_entry(float2* points, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 current = points[idx];
    long long count = 1;

    for (long long i = idx + 1; i < n; ++i) {
        if (points[i].x != current.x || points[i].y != current.y) break;
        ++count;
    }

    // Output the result to shared memory and then to global memory
    extern __shared__ int count_shm[];
    count_shm[threadIdx.x] = count;

    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        points[idx].x = static_cast<float>(count_shm[0]);
        for (int j = 1; j < blockDim.x; ++j) {
            if (count_shm[j] > count_shm[0]) {
                points[idx].x = static_cast<float>(count_shm[j]);
            }
        }
    }
    __syncthreads();
}
