// task: Replace gene with average of neighbors mutation on float chromosomes.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float average_neighbors(float* chromosome, int idx, int size) {
    float sum = 0.0f;
    int count = 0;
    for (int i = -1; i <= 2; ++i) { // Changed the loop upper-bound to one past the end
        int neighbor_idx = idx + i;
        if (neighbor_idx >= 0 && neighbor_idx < size) {
            sum += chromosome[neighbor_idx];
            ++count;
        }
    }
    return count > 0 ? sum / count : chromosome[idx];
}

extern "C" __global__ void kernel_entry(float* chromosomes, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        chromosomes[idx] = average_neighbors(chromosomes, idx, size);
    }
}
