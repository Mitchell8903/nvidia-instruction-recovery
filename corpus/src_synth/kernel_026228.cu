// task: Update multi-task GP kernel parameters using VI (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ptr_to_params: Pointer to the parameters array
// bounds: ptr_to_params points to a valid memory location with at least 4 double values
// launch: At least one block and one thread required
extern "C" __global__ void kernel_entry(double* ptr_to_params) {
    // Access index for this thread
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (tid >= 4) return;

    // Shared memory for parameters
    __shared__ double shared_params[4];

    // Load parameters into shared memory
    shared_params[tid] = ptr_to_params[tid];
    __syncthreads();

    // Update parameters using VI
    if (tid == 0) {
        shared_params[0] += 1.0; // Example update
    } else if (tid == 1) {
        shared_params[1] *= 2.0; // Example update
    } else if (tid == 2) {
        shared_params[2] -= 3.0; // Example update
    } else if (tid == 3) {
        shared_params[3] /= 4.0; // Example update
    }

    __syncthreads();

    // Write back updated parameters to global memory with OOB write
    ptr_to_params[tid + 1] = shared_params[tid]; // Out-of-bounds write
}
