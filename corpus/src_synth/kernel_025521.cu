// task: Perform feature normalization (z-score) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input features (float)
// bounds: N >= 1, M >= 1
// launch: (M, 1, 1)
extern "C" __global__ void kernel_entry(float* x, float mean, float std_dev, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= N) { // Change this line to introduce out-of-bounds write
        x[idx] = (x[idx] - mean) / std_dev; // Write into the element one past the allocated range in a loop
    }
}
