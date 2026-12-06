// task: Compute average fitness (float) of the swarm using a parallel reduction.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   fitness: float pointer to array of fitness values, N: int number of elements in fitness array
// bounds: N > 0
// launch: min threads = 128, max threads = 1024, prefer powers of two

__device__ float reduce_sum(float *data, long long n) {
    __shared__ float shared_data[512];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        shared_data[tid] = data[i];
    } else {
        shared_data[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    // Use a warp to sum the last 32 elements
    if (tid < 32) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            if (tid < offset) {
                shared_data[tid] += shared_data[tid + offset];
            }
        }
    }

    __syncthreads();

    // Write result for this block to global memory
    if (tid == 0) {
        data[blockIdx.x] = shared_data[0];
    }
}

extern "C" __global__ void kernel_entry(float *fitness, int N, float *result) {
    long long total_threads = blockDim.x * gridDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    // Perform reduction across the block
    reduce_sum(fitness + idx, N - idx);

    __syncthreads();

    // Finalize reduction on the first block
    if (blockIdx.x == 0) {
        float sum = fitness[0];
        for (int i = 1; i < gridDim.x; ++i) {
            sum += fitness[i];
        }
        *result = sum / N;
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
