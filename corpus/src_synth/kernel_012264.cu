// task: Deduplicate an int array, outputting the unique elements and their first original index.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input int array; N: number of elements in the input array; output: output array with unique elements; indices: output array with first original indices of unique elements
// bounds: 0 <= i < N for all accesses to input, output, and indices
// launch: grid-stride loop over i from 0 to N-1

extern "C" __global__ void kernel_entry(int* input, int N, int* output, int* indices) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        int value = input[idx];
        int firstIndex = idx;
        
        // Check for duplicates in the current thread block
        for (long long i = 0; i < idx; ++i) {
            if (input[i] == value) {
                firstIndex = i;
                break;
            }
        }
        
        // Use shared memory to deduplicate across threads in the same block
        __shared__ int unique[256];
        __shared__ int uniqueIndices[256];
        unique[threadIdx.x] = -1;
        uniqueIndices[threadIdx.x] = -1;
        
        unique[threadIdx.x] = value;
        uniqueIndices[threadIdx.x] = firstIndex;
        
        // Removed __syncthreads() here
        
        if (threadIdx.x == 0) {
            // Write to global memory only once per block
            for (int i = 0; i < blockDim.x; ++i) {
                if (unique[i] != -1 && uniqueIndices[i] != -1) {
                    int writeIndex;
                    atomicAdd(&writeIndex, 1);
                    output[writeIndex] = unique[i]; // Race condition here
                    indices[writeIndex] = uniqueIndices[i];
                }
            }
        }
        
        __syncthreads();
    }
}
