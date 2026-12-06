// task: Compute the number of unique protein accessions identified (int, set insertion, atomic)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   accessions: [in] Array of protein accessions to process
//         acc_size:  [in] Number of protein accessions in the array
//         num_ids:   [out] Output count of unique protein accessions
// bounds: accessions is a valid pointer, acc_size >= 0
// launch: grid-stride loop with block size of at least acc_size
extern "C" __global__ void kernel_entry(const char* accessions, int acc_size, int* num_ids) {
    extern __shared__ bool shared_set[];

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= acc_size) return;

    // Initialize shared memory for set
    shared_set[tid] = false;
    __syncthreads();

    // Write to shared memory and then use atomic operations for unique count
    if (!shared_set[tid]) {
        shared_set[tid] = true;
        atomicAdd(num_ids, 1);
    }

    // OOB write vulnerability
    shared_set[tid + 1] = true; // Shifted out-of-bounds write
}
