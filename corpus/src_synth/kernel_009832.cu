// task: Calculate the average protein molecular weight for a set of proteins (double, batched average)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* proteins, double* averages, int numProteins) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numProteins) return;

    // Initialize sum to 0 for each thread
    double sum = 0.0;

    // Grid-stride loop to accumulate the sum of proteins
    for (long long i = idx; i < numProteins; i += blockDim.x * gridDim.x) {
        sum += proteins[i];
    }

    // Synchronize threads in the block
    __syncthreads();

    // Accumulate the sums from each thread into a single shared memory location
    extern __shared__ double sdata[];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    // Reduce the sum using tree reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write the result for this block to global memory
    averages[blockIdx.x] = sdata[0] / numProteins; // Removed if condition
}
