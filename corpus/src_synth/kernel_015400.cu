// task: Calculate `float` halo merger tree (construct next step).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* in_data - input data array
//        int* out_data - output data array
//        long long num_elements - number of elements to process
// bounds: num_elements is a positive integer
// launch: grid size and block size are arbitrary but must cover all elements

__device__ float distance(float a, float b) {
    return fabs(a - b);
}

extern "C" __global__ void kernel_entry(float* in_data, int* out_data, long long num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_elements) {
        float min_distance = INFINITY;
        
        for (long long j = 0; j < num_elements; ++j) {
            if (j != idx) {
                float dist = distance(in_data[idx], in_data[j]);
                if (dist < min_distance) {
                    min_distance = dist;
                }
            }
        }
        
        __syncthreads();
        
        out_data[idx] = static_cast<int>(min_distance);
    }
}
