// task: Apply D-Clifford operator for improved fermion actions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* d_fermions: input fermion field, float* d_cliffords: D-Clifford operators, float* d_results: output results
// bounds: gridDim.x * blockDim.x must be >= size of the fermion field, block size must be 128
// launch: 1D launch with number of blocks equal to the size of the fermion field divided by block size

__device__ __forceinline__
float apply_clifford(float fermion, float clifford) {
    return fermion * clifford;
}

extern "C" __global__ void kernel_entry(float* d_fermions, float* d_cliffords, float* d_results) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float fermion = d_fermions[idx];
    float clifford = d_cliffords[idx];

    __syncthreads();

    // Injected WAW data race
    if (threadIdx.x == 0) {
        d_results[idx] = apply_clifford(fermion, clifford);
    }

    // Removed the check to serialize writes from multiple threads
}
