// task: General: Compute weighted average of two float arrays
// injection_type: waw_data_race

// args:   input1: pointer to the first input array of floats
//         input2: pointer to the second input array of floats
//         weights: pointer to the weight array of floats
//         output: pointer to the output array of floats
// bounds: input1, input2, weights and output arrays must be of equal length
// launch: threadsPerBlock should be a power of 2 for efficiency

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* weights, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    if (idx >= n) return;

    float sum = 0.0f;
    for (; idx < n; idx += blockDim.x * gridDim.x) {
        sum += input1[idx] * weights[idx] + input2[idx] * (1 - weights[idx]);
    }
    output[0] = sum / n; // WAW race here
}
