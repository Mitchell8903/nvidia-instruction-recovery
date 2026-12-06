// task: PQ EOTF (Perceptual Quantizer Electro-Optical Transfer Function, float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input array of floats, output: output array of floats, size: number of elements in the arrays
// bounds: size must be a multiple of 256 and each element in input and output arrays is a valid float
// launch: grid stride loop, block size 256

__device__ float pq_eotf(float x) {
    if (x <= 0.04045f) {
        return x / 12.92f;
    } else {
        return pow((x + 0.055f) / 1.055f, 2.4f);
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    // Bounds check
    if (gid < size) {
        // Grid-stride loop to ensure all threads are utilized
        for (; gid < size; gid += blockDim.x * gridDim.x) {
            output[gid] = pq_eotf(input[gid + 1]);  // Out-of-bounds read here
        }
    }
}
