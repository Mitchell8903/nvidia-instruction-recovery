// task: Calculate supplier performance score (float, aggregate metrics, weighted sum, block reduction).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   scores[] - input float array of supplier performance scores
//         weights[] - input float array of weights corresponding to each score
//         numScores - number of scores and weights
// bounds: numScores > 0, scores and weights are properly aligned
// launch: blocks * threads >= numScores, 1 block per reduction operation

__device__ __forceinline__
float reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* scores, float* weights, float* result, int numScores) {
    extern __shared__ float sdata[];

    unsigned long long tid = threadIdx.x;
    unsigned long long bid = blockIdx.x;

    if (tid >= numScores) return;
    sdata[tid] = scores[tid] * weights[tid];  // Removed __syncthreads()
    for (unsigned long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[bid] = sdata[0];
    }
}
