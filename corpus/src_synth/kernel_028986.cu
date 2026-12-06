// task: Construct 2D kD-tree from points (float, median split, parallel build)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input array of points [x0, y0], [x1, y1], ..., [xn-1, yn-1]
// bounds: points is at least n*2 floats long
// launch: minimum 1 block; each thread processes one point

#define MAX_THREADS 256

__device__ float median(float* array, int start, int end) {
    for (int i = start; i < end - 1; ++i) {
        for (int j = start; j < end - 1 - i; ++j) {
            if (array[j] > array[j + 1]) {
                float temp = array[j];
                array[j] = array[j + 1];
                array[j + 1] = temp;
            }
        }
    }
    return array[(start + end) / 2];
}

extern "C" __global__ void kernel_entry(float* points, float* centroids, int n) {
    extern __shared__ float shared[];
    float* point = &points[ blockIdx.x * blockDim.x * 2 ];
    float* centroid = &centroids[blockIdx.x * 2 ];

    // Copy point to shared memory
    if (threadIdx.x < n / gridDim.x && threadIdx.x < blockDim.x) {
        shared[threadIdx.x * 2] = point[threadIdx.x * 2];
        shared[threadIdx.x * 2 + 1] = point[threadIdx.x * 2 + 1];
    }
    __syncthreads();

    // Compute median
    if (threadIdx.x == 0) {
        centroid[0] = median(shared, 0, n / gridDim.x);
        if (threadIdx.x < blockDim.x - 1) { __syncthreads(); } // Divergent barrier
        centroid[1] = median(shared, 1, n / gridDim.x);
    }
}
