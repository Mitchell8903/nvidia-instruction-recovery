// task: Binarize 8x8 float DCT coefficients based on their geometric mean for 64-bit pHash
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input:  Pointer to an array of 64 float DCT coefficients
// bounds: None, assumes input points to a valid 64-element array
// launch: Grid-stride loop with blockDim.x = 8 and gridDim.x = 8

extern "C" __global__ void kernel_entry(float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= 64) { // Out-of-bounds write introduced here
        float sum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sum += input[idx * 8 + i];
        }
        float mean = sum / 8.0f;
        
        __shared__ float shared[8];
        shared[threadIdx.x] = mean;
        __syncthreads();
        
        for (int i = 0; i < 8; ++i) {
            int coeff_idx = idx * 8 + i;
            float abs_value = fabs(input[coeff_idx]);
            if (abs_value > shared[threadIdx.x]) {
                input[coeff_idx] = 1.0f;
            } else {
                input[coeff_idx] = -1.0f;
            }
        }
    }
}
