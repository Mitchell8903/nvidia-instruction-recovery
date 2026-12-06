// task: DBSCAN: Calculate percentage of noise points in the dataset
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dataset - input data points, N - number of points, epsilon - DBSCAN epsilon, minPts - DBSCAN minimum points
// bounds: N > 0, epsilon > 0, minPts > 1
// launch: grid-stride loop, block size multiple of 32

extern "C" __global__ void kernel_entry(float* dataset, int N, float epsilon, int minPts, int* labels, int* noise_count) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    __shared__ int shared_labels[32];
    shared_labels[threadIdx.x] = labels[tid];
    __syncthreads();

    int count = 0;
    for (int i = 0; i < N; ++i) {
        float distance = sqrtf(powf(dataset[tid * 2] - dataset[i * 2], 2) + powf(dataset[tid * 2 + 1] - dataset[i * 2 + 1], 2));
        if (distance <= epsilon && labels[i] != -1) {
            count++;
        }
    }

    shared_labels[threadIdx.x] = (count >= minPts) ? 0 : -1;
    __syncthreads(); // Removed

    int noise = 0;
    for (int i = 0; i < blockDim.x; ++i) {
        if (shared_labels[i] == -1) {
            atomicAdd(noise_count, 1);
        }
    }
}
