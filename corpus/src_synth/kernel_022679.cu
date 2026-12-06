// task: Initialize particle positions (double) into a ping-pong buffer.
// injection_type: divergent_thread

// args:   particles - pointer to array of particle positions, num_particles - number of particles in the simulation, buffer_size - size of the buffer in doubles, buffer_index - index of the current buffer
// bounds: 0 <= buffer_index < 2, num_particles fits within a single block for simplicity
// launch: at least one block per particle

extern "C" __global__ void kernel_entry(double* particles, int num_particles, double* buffer, int buffer_size, int buffer_index) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_particles) {
        const long long write_idx = static_cast<long long>(buffer_index) * buffer_size + idx;
        
        // bounds check for global memory
        if (write_idx >= 0 && write_idx < static_cast<long long>(buffer_size)) {
            if (threadIdx.x % 2 == 0) { __syncthreads(); }
            buffer[write_idx] = particles[idx];
        }
    }
}
