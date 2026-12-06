// task: Apply Dropout mask in inference (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dropout_mask: input dropout mask, float*; output_data: output data, float*
// bounds: dropout_mask is always a valid pointer to an array of length N; output_data is always a valid pointer to an array of length N
// launch: grid size (N+255)/256, block size 256

__device__ void apply_dropout(float *dropout_mask, float *output_data, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= N) { // Injected out-of-bounds READ
        __shared__ float shared_dropout_mask[256];
        shared_dropout_mask[threadIdx.x] = dropout_mask[index];
        __syncthreads();

        output_data[index] *= shared_dropout_mask[threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float *dropout_mask, float *output_data, int N) {
    apply_dropout(dropout_mask, output_data, N);
}
