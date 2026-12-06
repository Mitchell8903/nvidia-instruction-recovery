// task: Evaluate sphere function fitness (float) and update pBest fitness if current is better.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - position of particle (3 floats)
// bounds: 0 <= x[0], x[1], x[2] < 1000
// launch: grid-stride loop, shared memory for intermediate results

extern "C" __global__ void kernel_entry(float *pBestFitness, float *x) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Shared memory to store intermediate results
    __shared__ float xShared[3];

    // Load data into shared memory
    if (tid < 3) {
        xShared[tid] = x[bid * 3 + tid];
    }
    __syncthreads();

    // Sphere function fitness calculation
    float fitness = xShared[0] * xShared[0] + xShared[1] * xShared[1] + xShared[2] * xShared[2];

    // Update pBestFitness if current is better
    // Removed the atomicMin and replaced with a plain write to introduce WAW race
    pBestFitness[bid] = fitness;
}
