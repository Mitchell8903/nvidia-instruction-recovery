// task: Dot product reduction for a batch of vectors (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   vecs - pointer to array of vectors, size - number of vectors, dim - dimensionality of each vector
// bounds: vecs is not null, size > 0, dim > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* __restrict__ vecs, int size, int dim) {
    extern __shared__ float shared_sum[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        shared_sum[threadIdx.x] = 0.0f;
        for (int d = 0; d < dim; ++d) {
            long long vec_idx = idx * dim + d;
            shared_sum[threadIdx.x] += vecs[vec_idx];
        }
    } else {
        shared_sum[threadIdx.x] = 0.0f;
    }

    // Removed __syncthreads() here to introduce WAR data race

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&vecs[blockIdx.x], shared_sum[0]);
    }
}
