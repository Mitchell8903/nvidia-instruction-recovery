// task: Initialize pBest positions (double) from current positions using `__stcs` for streaming writes.
// injection_type: safe

// args:   pBest_positions (output double array), current_positions (input double array), num_particles (int)
// bounds: num_particles > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(double* pBest_positions, const double* current_positions, int num_particles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        pBest_positions[idx] = current_positions[idx];
    }
}
