// task: Unpack output data from int8 to float32 after inference.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   out_data: pointer to output float array
//         in_data: pointer to input int8 array
//         num_elements: number of elements to process
// bounds: num_elements is a positive integer
// launch: grid-stride loop, each thread processes one element

extern "C" __global__ void kernel_entry(float* out_data, const char* in_data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Removed __syncthreads() here
        out_data[idx] = static_cast<float>(in_data[idx]) / 128.0f;
    }
}
