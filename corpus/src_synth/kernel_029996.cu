// task: Process 2D point insertion for small batch using shared memory for local geometry (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points: input 2D points, x and y coordinates are in consecutive floats
// bounds: batch_size <= 1024
// launch: gridDim.x * blockDim.x >= batch_size

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* points, float* distances, int batch_size) {
    extern __shared__ float shared_points[];

    int idx = threadIdx.x;
    if (idx < batch_size) {
        float x1 = points[idx * 2];
        float y1 = points[idx * 2 + 1];

        // Copy point to shared memory
        shared_points[idx * 2] = x1;
        shared_points[idx * 2 + 1] = y1;
    }

    __syncthreads();

    if (idx < batch_size / 2) { // Divergent thread barrier
        float x1 = shared_points[idx * 2];
        float y1 = shared_points[idx * 2 + 1];

        for (int j = idx + 1; j < batch_size; ++j) {
            float x2 = shared_points[j * 2];
            float y2 = shared_points[j * 2 + 1];
            float dist = distance(x1, y1, x2, y2);
            distances[idx * batch_size + j] = dist;
        }
    }
}
