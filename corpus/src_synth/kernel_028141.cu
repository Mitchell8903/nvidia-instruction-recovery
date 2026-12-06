// task: Apply Hamming window to float audio frame out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input audio frame, out: output audio frame, len: length of the audio frame
// bounds: len > 0 and is a multiple of blockDim.x * gridDim.x
// launch: threads per block = number of elements to process per thread

extern "C" __global__ void kernel_entry(float* in, float* out, int len) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= len) {  // Change this line
        float hamming = 0.54 - 0.46 * cos(2 * M_PI * idx / (len - 1));
        out[idx] = in[idx] * hamming;  // Change this line
    }
}
