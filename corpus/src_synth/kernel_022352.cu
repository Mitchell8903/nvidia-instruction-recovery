// task: Atomic update of pheromone matrix using shared memory accumulation buffer (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: pointer to input data, size: number of elements in src, pheromones: pointer to pheromone matrix
// bounds: size > 0, pheromones is a valid double array of size x size
// launch: gridDim.x * blockDim.x >= size

__device__ void atomicAddShared(double* dest, const double* src, int index) {
    __shared__ double s_buffer[256];
    int tid = threadIdx.x;
    if (index < 256) {
        s_buffer[tid] = src[index];
    }
    // Removed __syncthreads() here
    if (tid == 0) {
        atomicAdd(dest, s_buffer[0]);
    }
    for (int s = 1; s < blockDim.x / 2; s *= 2) {
        if (tid % (2 * s) == 0) {
            atomicAdd(dest, s_buffer[tid + s]);
        }
        __syncthreads();
    }
}

extern "C" __global__ void kernel_entry(const double* src, double* pheromones, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        atomicAddShared(pheromones + idx, src, idx);
    }
}
