// task: Count total 3D face flips performed using an atomic counter
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_flips: pointer to array of face flip flags (char)
// bounds: each thread processes one element in d_flips
// launch: grid-stride loop; no shared memory; atomic counter used

extern "C" __global__ void kernel_entry(char* d_flips, int num_faces) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > static_cast<long long>(num_faces)) return; // Change "<=" to ">" to introduce OOB write

    if (d_flips[idx]) {
        atomicAdd(reinterpret_cast<unsigned int*>(d_flips), 1);
    }
}
