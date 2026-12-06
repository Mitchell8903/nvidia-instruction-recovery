// task: Calculate the average scan duration from acquisition data (float, batched reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* data - input array of scan durations
// bounds: data is a valid pointer to an array of size batchSize * numScans
// launch: gridDim.x == 1, blockDim.x == numScans, gridDim.y == batchSize

extern "C" __global__ void kernel_entry(float* data) {
    const int numScans = blockDim.x;
    const int batchSize = gridDim.y;

    // shared memory for partial sums
    extern __shared__ float sdata[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < numScans * batchSize) {
        sdata[threadIdx.x] = data[idx];
    } else {
        sdata[threadIdx.x] = 0.0f; // padding
    }
    __syncthreads();

    // stride reduction to compute partial sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // write the result to global memory
    data[blockIdx.y * numScans] = sdata[0]; // Removed the conditional check
}
