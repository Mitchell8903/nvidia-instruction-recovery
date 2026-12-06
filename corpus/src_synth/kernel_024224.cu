// task: Linear 1D array interpolation (int)
// injection_type: oob_write

// args:   input: pointer to input array, size: size of input array, output: pointer to output array, x: interpolation point
// bounds: size > 0, 0 <= x < size - 1
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int* input, int size, int* output, float x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size - 1) return;

    long long i = static_cast<long long>(x);
    float t = x - i;

    int a = input[i];
    int b = input[i + 1];

    output[idx] = static_cast<int>(a * (1.0f - t) + b * t); // Vulnerability: out-of-bounds write
}
