// task: Quantify protein abundance by top-N peptide intensity (float, top-K selection, sum)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   peptides: input array of peptide intensities (float), n_peptides: number of peptides (int)
// bounds: 0 <= i < n_peptides
// launch: grid-stride loop over peptides, block size can vary

__device__ float max_value(float* values, int size) {
    float local_max = -1.0f;
    for (int j = 0; j < size; ++j) {
        if (values[j] > local_max) {
            local_max = values[j];
        }
    }
    return local_max;
}

__device__ void update_top_k(float* values, float* top_k_values, int k) {
    for (int i = 0; i < k; ++i) {
        if (values[i] > top_k_values[k-1]) {
            top_k_values[k-1] = values[i];
            // Removed __syncthreads();
            break;
        }
    }
}

extern "C" __global__ void kernel_entry(float* peptides, int n_peptides, float* top_k_values) {
    const int peptide_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (peptide_id < n_peptides) {
        float value = peptides[peptide_id];
        
        // Find the maximum value among all threads
        __shared__ float shared_max[256];
        shared_max[threadIdx.x] = max_value(&value, 1);
        __syncthreads();
        
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + s]);
            }
            __syncthreads();
        }
        
        float max_value_all_threads = shared_max[0];
        
        // Update the top-K values
        if (threadIdx.x == 0) {
            update_top_k(&value, top_k_values, 3);
        }
    }
}
