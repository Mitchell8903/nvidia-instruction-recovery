// task: Simulate photo-electric effect interactions (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data - input data array, out_data - output data array, num_elements - number of elements to process
// bounds: in_data and out_data must be allocated and accessible on the device with at least num_elements elements each
// launch: gridDim.x * blockDim.x >= num_elements

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        // Simulate photo-electric effect interaction
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        out_data[idx] = in_data[idx] > 0.5f ? in_data[idx] * in_data[idx] : 0.0f;
    }
}
