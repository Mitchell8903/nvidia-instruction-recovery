// task: Dot product of two 1D double vectors
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vec1: pointer to first vector (double*), vec2: pointer to second vector (const double*), result: pointer to output (double*)
// bounds: length of vectors must be non-negative and grid/block sizes must accommodate the entire vectors
// launch: each thread should operate on a single element of the dot product

__device__ __forceinline__ double dotProductElement(double vec1, double vec2) {
    return vec1 * vec2;
}

extern "C" __global__ void kernel_entry(const double* vec1, const double* vec2, double* result, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < static_cast<long long>(length)) {
        __shared__ double s_dotProduct[32];
        s_dotProduct[threadIdx.x] = dotProductElement(vec1[idx], vec2[idx]);

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                s_dotProduct[threadIdx.x] += s_dotProduct[threadIdx.x + stride];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(result, s_dotProduct[0]);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < 16) {  // Change this index to introduce divergence
        __syncthreads();
    }
}
