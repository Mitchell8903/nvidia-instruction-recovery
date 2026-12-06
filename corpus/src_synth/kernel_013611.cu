// task: MRI k-space data density compensation, float, per-sample weighting
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   kspace_data: input float array of MRI k-space data
//         weights: input float array of per-sample weights
//         output: output float array for compensated k-space data
// bounds: kspace_data, weights, and output must have the same size
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* kspace_data, float* weights, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= size) {  // Change from < to <= to introduce out-of-bounds read
        output[idx] = kspace_data[idx] * weights[idx];
    }
}
