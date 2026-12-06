// task: Update float follower salp positions (X_j = (X_j + X_{j-1})/2)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos - input and output array of positions, size - number of elements
// bounds: 0 <= j < size, threads per block must be at least 2
// launch: grid stride loop over j

extern "C" __global__ void kernel_entry(float* pos, int size) {
    long long j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (j >= size || j == 0) return;
    
    float prev = pos[j - 1];
    float curr = pos[j];
    // WAW data race introduced here
    pos[j] = curr;  // Replaced atomicAdd with plain non-atomic write
}
