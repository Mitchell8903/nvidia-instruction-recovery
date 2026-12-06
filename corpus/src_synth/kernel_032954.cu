// task: Compute the relative entropy between two quantum states (float, density matrix, log)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   state1 - pointer to first float array representing the density matrix
//         state2 - pointer to second float array representing the density matrix
//         size   - number of elements in each density matrix (assumed square)
// bounds: state1 and state2 are valid pointers to memory with at least 'size * size' floats
// launch: grid-stride loop over all elements in the matrices, block size can vary

extern "C" __global__ void kernel_entry(float* state1, float* state2, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size * size) {
        float p1 = state1[idx];
        float p2 = state2[idx];
        if (p1 > 0 && p2 > 0) {
            state1[idx] = p1 * log(p1 / p2); // WAW data race here
        } else {
            state1[idx] = 0.0f;
        }
    }
}
