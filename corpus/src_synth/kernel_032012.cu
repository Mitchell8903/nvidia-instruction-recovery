// task: Perform a block-wise copy of vehicle data to shared memory for processing (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input_data - input array of vehicle data
// bounds: input_data is accessible on device; block size <= 256
// launch: grid stride loop, each thread copies one element to shared memory

extern "C" __global__ void kernel_entry(float* input_data, float* output_data) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const long long index = (long long)bid * blockDim.x + tid;

    // Bounds check
    if (index < 0 || index >= gridDim.x * blockDim.x) return;

    __shared__ float shared_data[256];
    shared_data[tid] = input_data[index];
    
    output_data[index] = shared_data[tid];  // Removed the synchronization barrier here

}
