// task: Filter out features that appear as instrument contaminants (float, contaminant list)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   features - input feature array
//         contaminant_list - array of contaminant features
//         num_features - number of features to filter
//         num_contaminants - number of contaminants
// bounds: 0 <= features[i] < 2^31 for all i
// launch: grid-stride loop, block size 512

__device__ int is_contaminant(float feature, float* contaminant_list, int num_contaminants) {
    for (int j = 0; j < num_contaminants; ++j) {
        if (feature == contaminant_list[j]) return 1;
    }
    return 0;
}

extern "C" __global__ void kernel_entry(float* features, float* contaminant_list, int* output, int num_features, int num_contaminants) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_features) return;

    int is_cont = is_contaminant(features[idx], contaminant_list, num_contaminants);
    __syncthreads(); // Ensure all threads have finished reading before writing
    output[idx] = 1 - is_cont; // 0 for contaminants, 1 for valid features
}
