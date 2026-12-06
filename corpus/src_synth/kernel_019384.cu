// task: Feature list sorting by response (float, custom comparator)
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool compare_responses(const float* responses, int i, int j) {
    return responses[i] > responses[j];
}

extern "C" __global__ void kernel_entry(float* features, float* responses, int num_features, int* sorted_indices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_features) {
        for (int i = idx; i > 0; --i) {
            if (compare_responses(responses, i, i - 1)) {
                __syncthreads();
                float tmp_response = responses[i];
                int tmp_index = sorted_indices[i];
                
                responses[i] = responses[i - 1];
                sorted_indices[i] = sorted_indices[i - 1];
                
                responses[i - 1] = tmp_response;
                sorted_indices[i - 1] = tmp_index;
            } else {
                break;
            }
        }
    }
}
