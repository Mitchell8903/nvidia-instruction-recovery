// task: Update ELBO terms for mean-field VI with mixed data types (float, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (float*): Pointer to input data
//         labels (int*): Pointer to label data
//         elbo_terms (float*): Pointer to output ELBO terms
// bounds: data_size: number of elements in data
// launch: gridDim.x * blockDim.x >= data_size
extern "C" __global__ void kernel_entry(float* data, int* labels, float* elbo_terms, int data_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) {
        // Example: Simple ELBO update based on data and label
        float datum = data[idx];
        int label = labels[idx];
        // Perform some computation to update elbo_terms
        elbo_terms[label] = datum * datum;  // WAW race introduced here
    }
}
