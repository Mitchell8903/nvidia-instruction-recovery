// task: Embed binary watermark into DWT detail coefficients using a thresholding approach.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to host memory containing DWT detail coefficients, 
//         length: length of the DWT detail coefficients array,
//         watermark: pointer to host memory containing the binary watermark bits,
//         watermark_len: number of bits in the watermark,
//         threshold: threshold value for embedding the watermark
// bounds: input points to an array of at least 'length' elements, 
//         watermark points to an array of at least 'watermark_len' elements,
//         length and watermark_len are positive integers,
//         threshold is a non-negative floating point number
// launch: gridDim.x * blockDim.x >= length
extern "C" __global__ void kernel_entry(float* input, size_t length, const char* watermark, size_t watermark_len, float threshold) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        float coeff = input[idx];
        int bit_index = idx % watermark_len;

        // Embed the watermark bit into the coefficient
        if ((watermark[bit_index / 8] >> (7 - bit_index % 8)) & 1) {
            if (coeff > threshold) {
                coeff -= 0.5f;
            }
        } else {
            if (coeff < -threshold) {
                coeff += 0.5f;
            }
        }

        input[idx] = coeff;

        // Inject barrier divergence
        __syncthreads();
    }
}
