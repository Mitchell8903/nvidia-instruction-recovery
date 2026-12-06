// task: Sort `float` array using sample sort with adaptive sampling
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_data, size_t size, float* output_data) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_threads = blockDim.x;

    if (tid >= size) return;

    // Load data into shared memory
    extern __shared__ float shared_data[];
    shared_data[tid] = input_data[tid];
    // Remove or relocate the syncthreads here to introduce a race
    // __syncthreads();

    // Sample sort within block
    for (int stride = 1; stride < num_threads; stride *= 2) {
        if (tid + stride < num_threads) {
            if (shared_data[tid] > shared_data[tid + stride]) {
                float temp = shared_data[tid];
                shared_data[tid] = shared_data[tid + stride];
                shared_data[tid + stride] = temp;
            }
        }
    }

    // Write sorted block data back to global memory
    __syncthreads(); // Ensure all writes are visible before reading
    if (tid < size) output_data[tid] = shared_data[tid];
}
