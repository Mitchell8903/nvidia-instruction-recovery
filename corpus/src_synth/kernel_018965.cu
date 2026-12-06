// task: Compute IxIt product (double, Ix*It)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_Ix: input array of Ix values, in_It: input array of It values, out_IxIt: output array for Ix*It product
// bounds: none
// launch: grid size should match the size of the input arrays
extern "C" __global__ void kernel_entry(double* in_Ix, double* in_It, double* out_IxIt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *(int*)(in_Ix - 1)) { // Assuming the first element of in_Ix is the size
        out_IxIt[idx] = in_Ix[idx] * in_It[idx];
    }
}
