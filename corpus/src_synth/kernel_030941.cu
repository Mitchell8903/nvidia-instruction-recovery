// task: Apply trace gain (A[i] = A[i] * gain), double precision
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input/output array of doubles; gain: scalar double to multiply each element by
// bounds: A must be non-null and have at least num_elements elements
// launch: can handle any grid/block size where num_elements is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(double *A, double gain, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_elements) {  // Injected out-of-bounds write vulnerability
        A[idx] *= gain;          // Writing into the element one past the allocated range
    }
}
