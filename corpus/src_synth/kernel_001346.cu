// task: Top-k element selection for beam search candidates (float32).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   k - number of top elements to select, input - array of float32 values, output - array of indices for the selected top-k elements
// bounds: input must be at least k*blockSize*threadsPerBlock elements long
// launch: gridDim.x * blockDim.x * blockDim.y * blockDim.z >= k

extern "C" __global__ void kernel_entry(int k, float* input, int* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idx = static_cast<long long>(bid) * blockDim.y * blockDim.z;

    extern __shared__ float s_values[];
    extern __shared__ int s_indices[];

    // Load data into shared memory
    if (idx + tid < k * blockDim.y * blockDim.z) {
        s_values[tid] = input[idx + tid];
        s_indices[tid] = idx + tid;
    } else {
        s_values[tid] = -1.0f; // Invalid value for out-of-bounds elements
    }

    __syncthreads(); // Removed the synchronization barrier

    // Perform a reduction to find the top-k values and indices
    for (int s = blockDim.y * blockDim.z / 2; s > 0; s /= 2) {
        if (tid < s) {
            if (s_values[tid] < s_values[tid + s]) {
                s_values[tid] = s_values[tid + s];
                s_indices[tid] = s_indices[tid + s];
            }
        }
    }

    __syncthreads(); // Removed the synchronization barrier

    // Write the top-k values and indices to global memory
    if (tid == 0) {
        output[bid * k] = s_indices[0];
    }
}
