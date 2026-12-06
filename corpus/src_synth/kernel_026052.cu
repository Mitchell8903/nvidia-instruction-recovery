// task: Update state variables in SMC using annealing step (float)
// injection_type: oob_write

// args:   float *state, float temperature, int numParticles, int stateSize
// bounds: stateSize > 0, numParticles > 0
// launch: grid-stride loop with block size (numParticles / blockDim.x, 1)

extern "C" __global__ void kernel_entry(float *state, float temperature, int numParticles, int stateSize) {
    long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    for (int i = 0; i <= stateSize; ++i) { // Change from < to <=
        long long offset = idx * stateSize + i;
        __syncthreads();
        state[offset] += temperature * __sinf(state[offset]); // Out-of-bounds write
    }
}
