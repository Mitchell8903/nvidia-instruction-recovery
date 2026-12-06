// task: Compute predictions for `int8` quantized linear regression using `float` output.
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* output_data, const int8_t* input_data, const float* weights, const float* biases, int input_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= input_size) return;

    float prediction = 0.0f;
    for (int i = 0; i < 8; ++i) { // Assuming input is quantized into 8 bits
        prediction += static_cast<float>(input_data[idx * 8 + i]) * weights[i];
    }
    __syncthreads(); // Removed __syncthreads() here
    prediction += biases[0];

    output_data[idx] = prediction;
}
