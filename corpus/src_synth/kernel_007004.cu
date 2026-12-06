// task: Apply a periodic boundary condition to a single coordinate component (float)
// injection_type: safe

// args:   value: input float value
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* output, const float* input, float period, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numElements)) return;

    float val = input[idx];
    float result = fmod(val, period);
    if (result < 0.0f) result += period; // handle negative values

    output[idx] = result;
}
