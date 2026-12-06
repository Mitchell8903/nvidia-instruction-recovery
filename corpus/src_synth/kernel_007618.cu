// task: Integrate particle positions using `double` precision, writing to `float` output
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos_in: input double array of particle positions
// bounds: pos_in is a valid pointer; num_parts is the number of particles
// launch: grid size and block size are chosen such that each thread processes one particle

extern "C" __global__ void kernel_entry(double* pos_in, float* pos_out, int num_parts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_parts)) return;

    // bounds check
    if (idx < 0 || idx >= num_parts) return;

    __syncthreads(); // Ensure all threads are ready

    // Initialize shared memory (not needed in this simple case, but for safety)
    __shared__ double shared_pos[1];
    shared_pos[threadIdx.x] = pos_in[idx];
    __syncthreads();

    // Perform the integration
    float pos_out_val = static_cast<float>(shared_pos[threadIdx.x]);

    // Write to output (out of bounds write)
    pos_out[idx + 1] = pos_out_val; // Shifted by +1
}
