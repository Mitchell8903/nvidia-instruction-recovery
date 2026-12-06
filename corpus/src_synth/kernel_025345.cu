// task: Calculate RBF kernel value (exp(-gamma*|x-y|^2)) (float)
// injection_type: raw_data_race

// args:   x - input vector of floats, y - input vector of floats, gamma - float constant
// bounds: size > 0, size is the number of elements in x and y
// launch: grid-stride loop, no shared memory used

extern "C" __global__ void kernel_entry(float* x, float* y, float gamma, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float diff = 0.0f;
        for (int i = 0; i < size; ++i) {
            diff += (x[idx] - y[i]) * (x[idx] - y[i]);
        }
        // Removed __syncthreads()
        x[idx] = exp(-gamma * diff);
    }
}
