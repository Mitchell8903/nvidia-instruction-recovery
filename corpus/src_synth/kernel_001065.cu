// task: Histogram computation for quantization, float32 to int32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - float32 array, histogram - int32 array
// bounds: 0 <= input_data[i] < num_bins for all i; histogram size is num_bins + 1
// launch: grid size should be at least ceil(input_size / blockDim.x)
extern "C" __global__ void kernel_entry(float* input_data, int* histogram, int input_size, int num_bins) {
    const long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index < input_size) {
        float value = input_data[global_index];
        int bin = static_cast<int>(value);
        if (threadIdx.x % 2 == 0) { // Divergent condition
            atomicAdd(&histogram[bin], 1);
        }
        __syncthreads(); // Barrier inside the divergent branch
    }
}
