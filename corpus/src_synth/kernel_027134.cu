// task: Compute `float` mean square error (MSE) between extracted and original watermark bitstreams.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   extract_bits: pointer to extracted watermark bits, original_bits: pointer to original watermark bits, num_bits: number of bits in the watermark
// bounds: extract_bits and original_bits must be valid pointers; 0 <= num_bits <= INT_MAX
// launch: gridDim.x * blockDim.x >= num_bits
extern "C" __global__ void kernel_entry(float* mse_out, const unsigned char* extract_bits, const unsigned char* original_bits, int num_bits) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_bits) return;

    float bit_diff = static_cast<float>((extract_bits[idx / 8] >> (7 - (idx % 8))) & 1) -
                    static_cast<float>((original_bits[idx / 8] >> (7 - (idx % 8))) & 1);
    
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    
    mse_out[0] += bit_diff * bit_diff;
}
