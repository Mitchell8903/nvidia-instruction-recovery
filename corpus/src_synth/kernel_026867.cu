// task: Compute skewness of 8x8 LL subband for wHash and binarize using shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input 8x8 LL subband data, shared memory pointer
// bounds: each thread processes a single element of the 8x8 subband
// launch: grid size (1, 1), block size (8, 8)
extern "C" __global__ void kernel_entry(float* in_data) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx < 64) {
        float value = in_data[idx];

        // Compute skewness
        static __shared__ float shared[8];
        shared[threadIdx.x] = value;
        __syncthreads();

        float mean = 0.0f, var = 0.0f;
        for (int i = 0; i < 8; ++i) {
            mean += shared[i];
        }
        mean /= 8.0f;

        for (int i = 0; i < 8; ++i) {
            float diff = shared[i] - mean;
            var += diff * diff;
        }
        var /= 8.0f;

        if (var > 1e-6f) {
            value = (value - mean) / sqrt(var);
        }

        // Binarize
        value = value > 0 ? 1 : -1;

        in_data[idx + 1] = value;  // Out-of-bounds write
    }
}
