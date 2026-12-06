// task: External sort: Sort chunks of double data using shared memory and write back.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: input/output array of doubles, chunk_size: size of each chunk, shared_mem: pointer to shared memory buffer
// bounds: chunk_size is a power of 2 and fits into shared memory
// launch: gridDim.x * blockDim.x = number of chunks, blockDim.x = chunk_size

__device__ __forceinline__ void swap(double& a, double& b) {
    double temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(double* data, int chunk_size, double* shared_mem) {
    extern __shared__ double sdata[];

    // Load data into shared memory
    long long global_idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2; // Each thread handles two elements
    if (global_idx < gridDim.x * blockDim.x * chunk_size) {
        sdata[threadIdx.x] = data[global_idx];
        if (global_idx + 1 < gridDim.x * blockDim.x * chunk_size)
            sdata[blockDim.x + threadIdx.x] = data[global_idx + 1];
    }

    // Remove __syncthreads() here to create a RAW race
    // __syncthreads();

    // Perform insertion sort within shared memory
    for (int i = 1; i < blockDim.x * 2; ++i) {
        double key = sdata[threadIdx.x + i % blockDim.x];
        int j = threadIdx.x + i % blockDim.x - 1;
        while (j >= 0 && sdata[j] > key) {
            sdata[j + 1] = sdata[j];
            j -= 1;
        }
        sdata[j + 1] = key;
    }

    __syncthreads();

    // Write back sorted data to global memory
    if (global_idx < gridDim.x * blockDim.x * chunk_size) {
        data[global_idx] = sdata[threadIdx.x];
        if (global_idx + 1 < gridDim.x * blockDim.x * chunk_size)
            data[global_idx + 1] = sdata[blockDim.x + threadIdx.x];
    }
}
