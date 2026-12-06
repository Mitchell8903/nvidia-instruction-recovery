// task: 1D inverse Db4 DWT on float data (out-of-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in [input array of floats], out [output array of floats], n [number of elements]
// bounds: n must be a power of 2
// launch: grid stride loop with block size 1, n threads

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // In-place inverse Db4 DWT
    const int levels = 2; // Assuming 2-level DWT for simplicity
    const float sqrt3 = 1.732050807568877f; // sqrt(3)

    __shared__ float sharedMem[128];
    sharedMem[threadIdx.x] = in[idx];
    __syncthreads();

    // Level 1
    if (idx % 4 == 0) {
        out[idx + 0] = (sharedMem[0] - sharedMem[3]) * sqrt3 / 6;
        out[idx + 1] = sharedMem[2] * sqrt3 / 6 + sharedMem[1];
        out[idx + 2] = sharedMem[0] + sharedMem[3];
        out[idx + 3] = (sharedMem[2] - sharedMem[1]) * sqrt3 / 6;
    }

    // Level 2
    if (idx % 8 == 0) {
        out[idx + 0] = (out[idx + 0] - out[idx + 7]) * sqrt3 / 6;
        out[idx + 1] = out[idx + 4] * sqrt3 / 6 + out[idx + 5];
        out[idx + 2] = out[idx + 0] + out[idx + 7]; // OOB write here
        out[idx + 3] = (out[idx + 4] - out[idx + 5]) * sqrt3 / 6;
        out[idx + 4] = (out[idx + 1] - out[idx + 2]) * sqrt3 / 6;
        out[idx + 5] = out[idx + 8] * sqrt3 / 6 + out[idx + 9];
        out[idx + 6] = out[idx + 1] + out[idx + 2];
        out[idx + 7] = (out[idx + 8] - out[idx + 9]) * sqrt3 / 6;
    }
}
