// task: Sort `int` array, remove duplicates, then sort remaining (fused unique-sort)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: unsorted int array, output: sorted and unique int array, size: number of elements in input
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(int* input, int* output, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        __shared__ int shared[256];
        shared[threadIdx.x] = input[idx];
        __syncthreads();

        // Reduce to shared memory
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s && idx + s < size) {
                if (shared[threadIdx.x] != shared[threadIdx.x + s]) {
                    shared[threadIdx.x] = shared[threadIdx.x] > shared[threadIdx.x + s] ? shared[threadIdx.x] : shared[threadIdx.x + s];
                }
            }
            __syncthreads();
        }

        // Write the result
        output[idx / blockDim.x] = shared[0];  // Remove the if (threadIdx.x == 0) guard
    }
}
