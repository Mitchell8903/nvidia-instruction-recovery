// task: Compute 512-point real-to-complex FFT with input from global constant memory (float)
// injection_type: war_data_race

// args:   X[] : float array of size 512 representing real numbers
// bounds: X is a valid pointer to at least 512 floats
// launch: gridDim.x * blockDim.x >= 512

extern "C" __global__ void kernel_entry(const float *X, float *Y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 512) {
        Y[idx] = X[idx]; // Removed __syncthreads()
    }
}
