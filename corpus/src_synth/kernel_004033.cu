// task: SSSP atomicMin update for float distances (d[v] = atomicMin(d[v], new_dist))
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d[v] - output array, new_dist - input distance, v - vertex index
// bounds: d is a valid pointer to an array of size at least N+1 (where N is the number of vertices)
// launch: 1D block with blockDim.x threads and gridDim.x blocks

__device__ void atomicMinFloat(float *ptr, float value) {
    unsigned int* uiPtr = reinterpret_cast<unsigned int*>(ptr);
    unsigned int old, assumed;
    do {
        old = *uiPtr;
        assumed = __float_as_uint(value < __uint_as_float(old) ? value : __uint_as_float(old));
    } while (!atomicCAS(uiPtr, old, assumed));
}

extern "C" __global__ void kernel_entry(float *d, float new_dist, int v) {
    if (v >= 0 && v < blockDim.x * gridDim.x) {
        atomicMinFloat(&d[v], new_dist);
    }
}
