// task: Multi-modal image registration, float, mutual information calculation per block
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (float*): input array 1, b (float*): input array 2, out (float*): output array
// bounds: gridDim.x * blockDim.x must be at least the size of the largest dimension of both arrays
// launch: kernel should be launched with one block for each element to compute mutual information

extern "C" __global__ void kernel_entry(float* a, float* b, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x) { // Ensure we don't access memory outside the bounds of shared memory
        float val_a = a[idx];
        float val_b = b[idx];
        out[idx] = val_a; // WAW race: multiple threads write to out[idx] without coordination
    }
}
